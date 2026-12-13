"""Cutoff-aware aggregate KPI and secondary-constraint calculations."""

from __future__ import annotations

from collections import defaultdict
from decimal import Decimal, InvalidOperation, ROUND_DOWN
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from models import Candidate, RequestConstraints
from tools import DataTools


_MONEY_IN_TEXT = re.compile(r"\$\s*(\d+(?:,\d{3})*(?:\.\d{1,2})?)")
_UNIT_VALUE_IN_REASON = re.compile(
    r"\b(?:contribution|margin)\s+is\s*\$\s*"
    r"(\d+(?:\.\d{1,2})?)\s+per\s+(?:qualifying\s+)?"
    r"(?:order|unit|outcome)\b",
    re.IGNORECASE,
)


def _aggregate_status(statuses: Sequence[str]) -> str:
    if statuses and all(status == "confirmed" for status in statuses):
        return "confirmed"
    if "confirmed" in statuses:
        return "partial_window"
    if "pending" in statuses:
        return "pending"
    return "unavailable"


def _decimal_value(
    value: object,
    field: str,
    *,
    optional: bool = False,
    currency: bool = False,
) -> Optional[Decimal]:
    if value is None:
        if optional:
            return None
        raise ValueError(f"{field} is missing")
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError(f"{field} must be a valid decimal number") from None
    if not result.is_finite() or result < 0:
        raise ValueError(f"{field} must be finite and non-negative")
    if currency:
        try:
            if result.quantize(Decimal("0.01")) != result:
                raise ValueError(f"{field} must have at most two decimal places")
        except InvalidOperation:
            raise ValueError(f"{field} is outside the supported currency range") from None
    return result


def _nonnegative_integer(value: object, field: str, *, optional: bool = False) -> Optional[int]:
    if value is None:
        if optional:
            return None
        raise ValueError(f"{field} is missing")
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative integer")
    return value


def _aggregate_scope_cap(items: Sequence[Dict[str, Any]], scope_id: str) -> Optional[Decimal]:
    caps = {
        _decimal_value(
            item["scope"].get("max_spend_usd"),
            f"{scope_id}.max_spend_usd",
            optional=True,
            currency=True,
        )
        for item in items
    }
    caps.discard(None)
    if len(caps) > 1:
        raise ValueError(f"{scope_id}: conflicting max_spend_usd values {sorted(caps)}")
    return next(iter(caps)) if caps else None


def _full_block_evidence(
    request: Mapping[str, Any],
    constraints: RequestConstraints,
    limit_records: Sequence[Mapping[str, Any]],
) -> Tuple[Optional[Decimal], Optional[str], Optional[str]]:
    """Return only explicit request prices or prices supported by signed block terms."""
    if constraints.full_block_amount_usd is not None:
        amount = _decimal_value(
            constraints.full_block_amount_usd,
            f"{request['case_id']}.full_block_amount_usd",
            currency=True,
        )
        return amount, str(request["case_id"]), None
    if not (constraints.requires_full_block or constraints.project_block_outcomes):
        return None, None, None

    for record in limit_records:
        reason = str(record.get("reason") or "")
        lower_reason = reason.lower()
        has_full_block_terms = (
            "full block price" in lower_reason
            or re.search(r"\bfull\s+\$\s*[\d,.]+\s+(?:booking|reservation)\b", reason, re.I)
            or "signed indivisible booking" in lower_reason
        )
        if not has_full_block_terms:
            continue
        price_match = _MONEY_IN_TEXT.search(reason)
        if price_match is None:
            return None, None, f"{record.get('limit_id')}: signed block price is missing"
        quoted_amount = _decimal_value(
            price_match.group(1).replace(",", ""),
            f"{record.get('limit_id')}.quoted_block_amount",
            currency=True,
        )
        cap = _decimal_value(
            record.get("max_spend_usd"),
            f"{record.get('limit_id')}.max_spend_usd",
            optional=True,
            currency=True,
        )
        if cap is not None and cap != quoted_amount:
            return (
                None,
                str(record.get("limit_id")),
                f"signed quote ${quoted_amount} conflicts with ad cap ${cap}",
            )
        return quoted_amount, str(record.get("limit_id")), None
    return None, None, "no explicit or signed full-block amount is available"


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
    """Aggregate delivery records to one ad/scope candidate using cutoff-valid evidence."""
    case_id = str(request["case_id"])
    campaign_id = str(request["campaign_id"])
    as_of = str(request["as_of"])
    scopes = tools.case_scopes(case_id)
    ads = {str(row["ad_id"]): row for row in tools.campaign_ads(campaign_id)}
    grouped: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)

    scopes_by_id: Dict[str, Dict[str, Any]] = {}
    for scope in scopes:
        scope_id = str(scope["scope_id"])
        prior_scope = scopes_by_id.get(scope_id)
        if prior_scope is not None:
            if prior_scope != scope:
                raise ValueError(f"{case_id}/{scope_id}: conflicting scope records")
            continue
        scopes_by_id[scope_id] = scope

    for scope in scopes_by_id.values():
        if int(scope.get("eligible") or 0) != 1:
            continue
        scope_id = str(scope["scope_id"])
        deliveries_by_id: Dict[str, Dict[str, Any]] = {}
        for delivery in tools.deliveries_for_scope(scope_id, as_of):
            delivery_id = str(delivery["delivery_id"])
            prior = deliveries_by_id.get(delivery_id)
            if prior is not None:
                if prior != delivery:
                    raise ValueError(
                        f"{case_id}/{scope_id}/{delivery_id}: conflicting duplicate delivery rows"
                    )
                continue
            deliveries_by_id[delivery_id] = delivery
        for delivery in deliveries_by_id.values():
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
        delivery_outcomes: List[Dict[str, Any]] = []
        delivery_secondary: List[Dict[str, Any]] = []
        spend = Decimal("0")
        impressions = 0
        clicks = 0
        scope_cap = _aggregate_scope_cap(items, scope_id)
        ad_cap = tools.ad_limit(scope_id, ad_id, as_of)
        if ad_cap is not None:
            ad_cap = _decimal_value(
                ad_cap, f"{scope_id}/{ad_id}.max_spend_usd", currency=True
            )
        limit_records = tools.ad_limit_records(scope_id, ad_id, as_of)
        full_block_amount, full_block_source_id, full_block_issue = _full_block_evidence(
            request, constraints, limit_records
        )

        seen_outcome_reports: Dict[str, str] = {}
        seen_secondary_reports: Dict[str, str] = {}
        for item in items:
            delivery = item["delivery"]
            delivery_id = str(delivery["delivery_id"])
            outcome = tools.outcome_for_delivery(
                delivery_id, str(request["success_event"]), as_of
            )
            secondary = tools.secondary_for_delivery(
                delivery_id, constraints.secondary_metric, as_of
            )
            for record, seen, label in (
                (outcome, seen_outcome_reports, "outcome"),
                (secondary, seen_secondary_reports, "secondary"),
            ):
                report_id = record.get("report_id")
                if report_id is not None:
                    report_id = str(report_id)
                    prior_delivery = seen.get(report_id)
                    if prior_delivery is not None and prior_delivery != delivery_id:
                        raise ValueError(
                            f"{case_id}/{ad_id}/{scope_id}: {label} report "
                            f"{report_id} is attached to multiple deliveries"
                        )
                    seen[report_id] = delivery_id

            spend += _decimal_value(
                delivery.get("spend_usd"),
                f"{case_id}/{delivery_id}.spend_usd",
                currency=True,
            ) or Decimal("0")
            impressions += _nonnegative_integer(
                delivery.get("impressions"),
                f"{case_id}/{delivery_id}.impressions",
                optional=True,
            ) or 0
            clicks += _nonnegative_integer(
                delivery.get("clicks"),
                f"{case_id}/{delivery_id}.clicks",
                optional=True,
            ) or 0
            delivery_item = {**item, "outcome": outcome, "secondary": secondary}
            delivery_outcomes.append(outcome)
            delivery_secondary.append(secondary)
            evidence_records.append(delivery_item)

        outcome_status = _aggregate_status(
            [str(row["status"]) for row in delivery_outcomes]
        )
        known_outcomes: List[int] = []
        for delivery, outcome in zip(items, delivery_outcomes):
            report_id = outcome.get("report_id") or str(delivery["delivery"]["delivery_id"])
            if outcome["status"] == "confirmed":
                known_outcomes.append(_nonnegative_integer(
                    outcome.get("count"),
                    f"{case_id}/{report_id}.count",
                ) or 0)
            elif outcome.get("count") is not None:
                raise ValueError(
                    f"{case_id}/{report_id}: non-confirmed outcome has a count"
                )
        observed_confirmed_outcomes = (
            sum(known_outcomes) if known_outcomes else None
        )
        outcome_count = (
            observed_confirmed_outcomes if outcome_status == "confirmed" else None
        )
        outcome_report_ids = list(seen_outcome_reports)

        secondary_status = _aggregate_status(
            [str(row["status"]) for row in delivery_secondary]
        )
        known_secondary: List[Dict[str, Any]] = []
        for delivery, row in zip(items, delivery_secondary):
            if row["status"] == "confirmed":
                report_id = row.get("report_id") or str(delivery["delivery"]["delivery_id"])
                numerator = _nonnegative_integer(
                    row.get("numerator"), f"{case_id}/{report_id}.numerator"
                )
                denominator = _nonnegative_integer(
                    row.get("denominator"), f"{case_id}/{report_id}.denominator"
                )
                if denominator == 0:
                    raise ValueError(
                        f"{case_id}/{report_id}.denominator must be positive for confirmed evidence"
                    )
                if numerator > denominator:
                    raise ValueError(
                        f"{case_id}/{report_id}: secondary numerator exceeds denominator"
                    )
                known_secondary.append({
                    "numerator": numerator,
                    "denominator": denominator,
                })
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
        secondary_report_ids = list(seen_secondary_reports)
        meets = _meets(
            secondary_value,
            constraints.secondary_operator,
            constraints.secondary_limit,
        ) if secondary_status == "confirmed" else None

        primary_value: Optional[Decimal] = None
        primary_status = outcome_status
        projected_outcomes: Optional[int] = None
        projected_net_value: Optional[Decimal] = None
        projection_status: Optional[str] = None
        allocation_value: Optional[Decimal] = None
        allocation_value_status = "confirmed"
        unit_value_source_id: Optional[str] = None
        unit_value: Optional[Decimal] = None
        incentive = constraints.unit_value_by_ad.get(
            "__incentive__", Decimal("0")
        )
        if constraints.objective == "net_value":
            raw_unit_value = constraints.unit_value_by_ad.get(
                ad_id, constraints.unit_value_by_ad.get("*")
            )
            if raw_unit_value is not None:
                unit_value = _decimal_value(
                    raw_unit_value, f"{case_id}/{ad_id}.unit_value"
                )
                unit_value_source_id = case_id
            else:
                for limit_record in limit_records:
                    reason = str(limit_record.get("reason") or "")
                    match = _UNIT_VALUE_IN_REASON.search(reason)
                    if match:
                        unit_value = _decimal_value(
                            match.group(1),
                            f"{limit_record.get('limit_id')}.unit_value",
                        )
                        unit_value_source_id = str(limit_record["limit_id"])
                        break
            incentive = _decimal_value(
                incentive, f"{case_id}.incentive_cost_usd"
            ) or Decimal("0")

        if outcome_status == "confirmed" and outcome_count is not None:
            if constraints.objective == "cost_per_outcome":
                if outcome_count > 0:
                    primary_value = spend / Decimal(outcome_count)
                    primary_status = "confirmed"
                else:
                    primary_status = "unavailable"
            elif constraints.objective == "max_confirmed_outcomes":
                primary_value = Decimal(outcome_count)
                primary_status = "confirmed"
            elif constraints.objective == "net_value":
                if unit_value is not None or outcome_count == 0:
                    contribution = (
                        Decimal(outcome_count) * ((unit_value or Decimal("0")) - incentive)
                    )
                    primary_value = contribution - spend
                    primary_status = "confirmed"
                else:
                    primary_status = "unavailable"

        if primary_status == "confirmed" and primary_value is not None:
            allocation_value = primary_value
        else:
            allocation_value_status = primary_status

        if constraints.project_block_outcomes:
            projection_status = "unavailable"
            allocation_value = None
            allocation_value_status = "unavailable"
            projection_issue = full_block_issue
            if outcome_status == "confirmed" and outcome_count is not None:
                if full_block_amount is None:
                    projection_issue = projection_issue or (
                        "no explicit or signed full-block amount is available"
                    )
                elif spend <= 0:
                    projection_issue = "historical spend must be positive to project outcomes"
                elif full_block_amount > constraints.budget_usd:
                    projection_issue = "full-block amount exceeds the request budget"
                elif scope_cap is not None and full_block_amount > scope_cap:
                    projection_issue = "full-block amount exceeds the scope cap"
                elif ad_cap is not None and full_block_amount > ad_cap:
                    projection_issue = "full-block amount exceeds the ad cap"
                elif constraints.objective == "net_value" and unit_value is None:
                    projection_issue = "signed per-outcome contribution is unavailable"
                else:
                    projected_outcomes = int(
                        (
                            full_block_amount * Decimal(outcome_count) / spend
                        ).to_integral_value(rounding=ROUND_DOWN)
                    )
                    if constraints.objective == "max_confirmed_outcomes":
                        allocation_value = Decimal(projected_outcomes)
                        allocation_value_status = "projected"
                        projection_status = "projected"
                    elif constraints.objective == "net_value":
                        projected_net_value = (
                            Decimal(projected_outcomes) * (unit_value - incentive)
                            - full_block_amount
                        )
                        allocation_value = projected_net_value
                        allocation_value_status = "projected"
                        projection_status = "projected"
                    else:
                        projection_issue = (
                            "this objective has no explicitly defined block projection"
                        )
            if projection_issue and full_block_issue is None:
                full_block_issue = projection_issue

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
            observed_confirmed_outcomes=observed_confirmed_outcomes,
            full_block_amount_usd=full_block_amount,
            full_block_source_id=full_block_source_id,
            full_block_issue=full_block_issue,
            projected_net_value=projected_net_value,
            allocation_value=allocation_value,
            allocation_value_status=allocation_value_status,
            projection_status=projection_status,
        ))
    return candidates, evidence_records
