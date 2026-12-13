"""Cutoff-aware aggregate KPI and secondary-constraint calculations."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal, ROUND_DOWN
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from models import Candidate, RequestConstraints
from tools import DataTools


def _aggregate_status(statuses: Sequence[str]) -> str:
    if statuses and all(status == "confirmed" for status in statuses):
        return "confirmed"
    if "confirmed" in statuses:
        return "partial_window"
    if "pending" in statuses:
        return "pending"
    return "unavailable"


def _meets(value: Optional[Decimal], operator: str, limit: Decimal) -> Optional[bool]:
    if value is None:
        return None
    if operator == "<=":
        return value <= limit
    if operator == ">=":
        return value >= limit
    if operator == "<":
        return value < limit
    if operator == ">":
        return value > limit
    return None


def aggregate_candidates(
    request: Mapping[str, Any],
    constraints: RequestConstraints,
    tools: DataTools,
) -> Tuple[List[Candidate], List[Dict[str, Any]]]:
    """Aggregate multiple delivery rows to one ad/scope candidate without snapshot sums."""
    scopes = tools.case_scopes(str(request["case_id"]))
    ads = {row["ad_id"]: row for row in tools.campaign_ads(str(request["campaign_id"]))}
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)

    for scope in scopes:
        if int(scope.get("eligible") or 0) != 1:
            continue
        scope_id = str(scope["scope_id"])
        for delivery in tools.deliveries_for_scope(scope_id, str(request["as_of"])):
            ad_id = str(delivery["ad_id"])
            if ad_id in ads:
                grouped[(ad_id, scope_id)].append({
                    "delivery": delivery,
                    "scope": scope,
                    "ad": ads[ad_id],
                })

    candidates: List[Candidate] = []
    evidence_records: List[Dict[str, Any]] = []
    for (ad_id, scope_id), items in sorted(grouped.items()):
        items.sort(key=lambda item: str(item["delivery"]["delivery_id"]))
        delivery_outcomes = []
        delivery_secondary = []
        spend = Decimal("0")
        impressions = 0
        clicks = 0
        scope_cap_value = items[0]["scope"].get("max_spend_usd")
        scope_cap = (
            Decimal(str(scope_cap_value))
            if scope_cap_value is not None else None
        )
        ad_cap = tools.ad_limit(scope_id, ad_id, str(request["as_of"]))
        limit_records = tools.ad_limit_records(
            scope_id, ad_id, str(request["as_of"])
        )
        for item in items:
            delivery = item["delivery"]
            delivery_id = str(delivery["delivery_id"])
            delivery_item = {
                **item,
                "outcome": tools.outcome_for_delivery(
                    delivery_id,
                    str(request["success_event"]),
                    str(request["as_of"]),
                ),
                "secondary": tools.secondary_for_delivery(
                    delivery_id,
                    constraints.secondary_metric,
                    str(request["as_of"]),
                ),
            }
            delivery_outcomes.append(delivery_item["outcome"])
            delivery_secondary.append(delivery_item["secondary"])
            if delivery.get("spend_usd") is not None:
                spend += Decimal(str(delivery["spend_usd"]))
            impressions += int(delivery.get("impressions") or 0)
            clicks += int(delivery.get("clicks") or 0)
            evidence_records.append(delivery_item)

        outcome_status = _aggregate_status(
            [row["status"] for row in delivery_outcomes]
        )
        known_outcomes = [
            row["count"] for row in delivery_outcomes
            if row["status"] == "confirmed" and row["count"] is not None
        ]
        outcome_count = (
            sum(int(value) for value in known_outcomes)
            if known_outcomes else None
        )
        outcome_report_ids = [
            row["report_id"] for row in delivery_outcomes if row.get("report_id")
        ]

        secondary_status = _aggregate_status(
            [row["status"] for row in delivery_secondary]
        )
        known_secondary = [
            row for row in delivery_secondary
            if row["status"] == "confirmed"
            and row["numerator"] is not None
            and row["denominator"] is not None
        ]
        secondary_num = (
            sum(int(row["numerator"]) for row in known_secondary)
            if known_secondary else None
        )
        secondary_den = (
            sum(int(row["denominator"]) for row in known_secondary)
            if known_secondary else None
        )
        secondary_value = (
            Decimal(100) * Decimal(secondary_num) / Decimal(secondary_den)
            if secondary_num is not None and secondary_den
            else None
        )
        if secondary_den == 0:
            secondary_status = "unavailable"
        secondary_report_ids = [
            row["report_id"] for row in delivery_secondary if row.get("report_id")
        ]
        meets = _meets(
            secondary_value,
            constraints.secondary_operator,
            constraints.secondary_limit,
        ) if secondary_status == "confirmed" else None

        primary_value: Optional[Decimal] = None
        primary_status = outcome_status
        projected_outcomes: Optional[int] = None
        unit_value_source_id: Optional[str] = None
        if outcome_status == "confirmed" and outcome_count is not None:
            if constraints.objective == "cost_per_outcome":
                if outcome_count > 0 and spend > 0:
                    primary_value = spend / Decimal(outcome_count)
                else:
                    primary_status = "unavailable"
            elif constraints.objective == "max_confirmed_outcomes":
                if (
                    constraints.project_block_outcomes
                    and ad_cap is not None
                    and spend > 0
                ):
                    projected_outcomes = int(
                        (ad_cap * Decimal(outcome_count) / spend).to_integral_value(
                            rounding=ROUND_DOWN
                        )
                    )
                    primary_value = Decimal(projected_outcomes)
                    primary_status = "projected"
                else:
                    primary_value = Decimal(outcome_count)
            elif constraints.objective == "net_value":
                unit_value = constraints.unit_value_by_ad.get(
                    ad_id, constraints.unit_value_by_ad.get("*")
                )
                if unit_value is None:
                    for limit_record in limit_records:
                        reason = str(limit_record.get("reason") or "")
                        match = re.search(
                            r"\b(?:contribution|margin)\s+is\s*\$\s*"
                            r"(\d+(?:\.\d+)?)\s+per\s+(?:qualifying\s+)?"
                            r"(?:order|unit|outcome)\b",
                            reason,
                            flags=re.IGNORECASE,
                        )
                        if match:
                            unit_value = Decimal(match.group(1))
                            unit_value_source_id = str(limit_record["limit_id"])
                            break
                incentive = constraints.unit_value_by_ad.get(
                    "__incentive__", Decimal("0")
                )
                if unit_value is not None and spend > 0:
                    if (
                        constraints.project_block_outcomes
                        and ad_cap is not None
                    ):
                        projected_outcomes = int(
                            (ad_cap * Decimal(outcome_count) / spend).to_integral_value(
                                rounding=ROUND_DOWN
                            )
                        )
                        primary_value = (
                            Decimal(projected_outcomes) * (unit_value - incentive)
                            - ad_cap
                        )
                        primary_status = "projected"
                    else:
                        primary_value = (
                            Decimal(outcome_count) * (unit_value - incentive) - spend
                        ) / spend
                else:
                    primary_status = "unavailable"

        candidates.append(Candidate(
            ad_variant_id=ad_id,
            scope_id=scope_id,
            delivery_ids=[
                str(item["delivery"]["delivery_id"]) for item in items
            ],
            historical_spend=spend,
            qualifying_outcomes=outcome_count,
            outcome_status=outcome_status,
            outcome_report_ids=outcome_report_ids,
            primary_value=primary_value,
            primary_status=primary_status,
            secondary_value=secondary_value,
            secondary_numerator=secondary_num,
            secondary_denominator=secondary_den,
            secondary_status=secondary_status,
            secondary_report_ids=secondary_report_ids,
            secondary_meets_limit=meets,
            scope_cap=scope_cap,
            ad_cap=ad_cap,
            projected_outcomes=projected_outcomes,
            unit_value_source_id=unit_value_source_id,
            impressions=impressions,
            clicks=clicks,
        ))
    return candidates, evidence_records
