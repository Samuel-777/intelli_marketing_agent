import math
import re
from typing import Dict, List, Optional, Tuple

from models import Candidate
from tools import DataTools


class CampaignAgent:
    def __init__(self, root: str):
        self.tools = DataTools(root)

    @staticmethod
    def _meets_limit(value: Optional[float], operator: str, limit: float) -> Optional[bool]:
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

    @staticmethod
    def _float(value) -> Optional[float]:
        try:
            if value is None or str(value).strip() == "":
                return None
            return float(value)
        except (TypeError, ValueError):
            return None

    def _ad_signed_value(self, request: Dict, ad_id: str) -> Optional[float]:
        patterns = [
            rf"{re.escape(ad_id)}[^$]*?\$\s*(\d+(?:\.\d+)?)",
            rf"\$\s*(\d+(?:\.\d+)?)\s+per[^.]*\b{re.escape(ad_id)}\b",
            rf"\b{re.escape(ad_id)}\b[^$]*\$\s*(\d+(?:\.\d+)?)",
        ]
        question = str(request.get("question", ""))
        for pattern in patterns:
            match = re.search(pattern, question, flags=re.IGNORECASE)
            if match:
                return float(match.group(1))
        return None

    def candidates(self, request: Dict) -> Tuple[List[Candidate], List[Dict]]:
        case_id = request["case_id"]
        campaign_id = request["campaign_id"]
        as_of = request["as_of"]
        success_event = request["success_event"]
        secondary_metric = request["secondary_metric"]
        secondary_limit = self._float(request["secondary_limit_pct"])
        operator = request["secondary_operator"]

        scopes = self.tools.case_scopes(case_id)
        client_ads = {row["ad_id"]: row for row in self.tools.campaign_ads(campaign_id)}
        candidates: List[Candidate] = []
        evidence: List[Dict] = []

        for scope in scopes:
            if not scope.get("eligible"):
                continue
            scope_id = scope["scope_id"]
            scope_cap = self._float(scope["max_spend_usd"])
            if scope_cap is None:
                scope_cap = float("inf")
            for delivery in self.tools.deliveries_for_scope(scope_id, as_of):
                ad_id = delivery["ad_id"]
                if ad_id not in client_ads:
                    continue
                outcome = self.tools.outcome_for_delivery(
                    delivery["delivery_id"], success_event, as_of
                )
                secondary = self.tools.secondary_for_delivery(
                    delivery["delivery_id"], secondary_metric, as_of
                )
                meets = self._meets_limit(
                    secondary["value"], operator, secondary_limit
                ) if secondary_limit is not None else None
                ad_cap = self.tools.ad_limit(scope_id, ad_id, as_of)
                spend = float(delivery["spend_usd"] or 0)
                outcomes = outcome["count"]
                if outcome["status"] == "confirmed" and outcomes is not None:
                    primary = spend / outcomes if outcomes > 0 else None
                else:
                    primary = None
                if request["objective"] == "net_value":
                    unit_value = self._ad_signed_value(request, ad_id)
                    if unit_value is not None and outcomes is not None:
                        incentive = self._float(request["incentive_cost_usd"])
                        incentive = incentive or 0.0
                        primary = (
                            outcomes * (unit_value - incentive) - spend
                        ) / spend if spend > 0 else None
                if request["objective"] == "max_confirmed_outcomes":
                    primary = float(outcomes) if outcomes is not None else None

                candidates.append(Candidate(
                    ad_variant_id=ad_id,
                    scope_id=scope_id,
                    delivery_id=delivery["delivery_id"],
                    historical_spend=spend,
                    qualifying_outcomes=int(outcomes) if outcomes is not None else 0,
                    primary_value=primary,
                    secondary_value=secondary["value"],
                    secondary_status=secondary["status"],
                    secondary_meets_limit=meets,
                    scope_cap=scope_cap,
                    ad_cap=ad_cap,
                ))
                evidence.append({
                    "delivery": delivery,
                    "outcome": outcome,
                    "secondary": secondary,
                    "scope": scope,
                    "ad": client_ads[ad_id],
                })
        return candidates, evidence

    def _candidate_sort_key(self, request: Dict, candidate: Candidate) -> Tuple:
        if request["objective"] == "max_confirmed_outcomes":
            return (-1 * (candidate.primary_value or -1), candidate.primary_value is None)
        if request["objective"] == "net_value":
            return (-1 * (candidate.primary_value or -float("inf")), candidate.primary_value is None)
        return (candidate.primary_value if candidate.primary_value is not None else float("inf"),
                candidate.primary_value is None)

    def allocate(self, request: Dict, candidates: List[Candidate]) -> List[Dict]:
        budget = float(request["budget_usd"])
        if budget <= 0:
            return []
        eligible = [
            c for c in candidates
            if c.secondary_meets_limit is True
            and c.qualifying_outcomes > 0
            and c.primary_value is not None
        ]
        # Minimum proven outcome rules are honored when stated explicitly.
        minimum_match = re.search(
            r"(?:Require|requires?) at least (\d+) confirmed outcomes",
            str(request["question"]),
            flags=re.IGNORECASE,
        )
        if minimum_match:
            minimum = int(minimum_match.group(1))
            eligible = [
                c for c in eligible if c.qualifying_outcomes >= minimum
            ]
        eligible.sort(key=lambda c: self._candidate_sort_key(request, c))

        allocations: List[Dict] = []
        remaining = budget
        scope_remaining: Dict[str, float] = {}
        ad_scope_remaining: Dict[Tuple[str, str], float] = {}
        used: set = set()

        for candidate in eligible:
            if remaining <= 0:
                break
            key = (candidate.ad_variant_id, candidate.scope_id)
            if key in used:
                continue
            scope_left = scope_remaining.setdefault(
                candidate.scope_id, candidate.scope_cap
            )
            ad_left = ad_scope_remaining.setdefault(key, candidate.ad_cap)
            available = min(remaining, scope_left, ad_left)
            if not math.isfinite(available) or available <= 0:
                available = min(remaining, scope_left)
            if available <= 0:
                continue

            question = str(request["question"]).lower()
            no_partial = "no partial blocks" in question
            if no_partial:
                block = candidate.ad_cap
                if math.isfinite(block) and block > 0:
                    available = min(block, remaining, scope_left)
                    if available + 1e-9 < block:
                        continue

            allocation = round(available, 2)
            if allocation <= 0:
                continue
            allocations.append({
                "ad_variant_id": candidate.ad_variant_id,
                "scope": {"scope_id": candidate.scope_id},
                "allocation_usd": allocation,
            })
            remaining = round(remaining - allocation, 2)
            scope_remaining[candidate.scope_id] = round(scope_left - allocation, 2)
            ad_scope_remaining[key] = round(ad_left - allocation, 2)
            used.add(key)
        return allocations

    def plan(self, request: Dict) -> Dict:
        candidates, evidence = self.candidates(request)
        allocations = self.allocate(request, candidates)
        budget = float(request["budget_usd"])
        allocated = round(sum(row["allocation_usd"] for row in allocations), 2)

        limit = self._float(request["secondary_limit_pct"])
        decision_metrics: List[Dict] = []
        for candidate in candidates:
            if request["objective"] == "net_value":
                primary_name = "net_value_per_historical_ad_dollar"
            elif request["objective"] == "max_confirmed_outcomes":
                primary_name = "confirmed_outcomes"
            else:
                primary_name = "cost_per_outcome"
            primary_status = "confirmed" if candidate.primary_value is not None else "unavailable"
            if candidate.secondary_status == "pending":
                primary_status = "confirmed"
            decision_metrics.append({
                "ad_variant_id": candidate.ad_variant_id,
                "scope": {"scope_id": candidate.scope_id},
                "spend_usd": round(candidate.historical_spend, 2),
                "qualifying_outcomes": candidate.qualifying_outcomes,
                "primary": {
                    "name": primary_name,
                    "value": round(candidate.primary_value, 2) if candidate.primary_value is not None else None,
                    "unit": "USD" if primary_name in (
                        "cost_per_outcome", "net_value_per_historical_ad_dollar"
                    ) else "count",
                    "status": "confirmed" if candidate.primary_value is not None else candidate.secondary_status,
                },
                "secondary": {
                    "name": request["secondary_metric"],
                    "value": round(candidate.secondary_value, 2) if candidate.secondary_value is not None else None,
                    "unit": "percent",
                    "status": candidate.secondary_status,
                    "limit": limit,
                    "operator": request["secondary_operator"],
                    "meets_limit": candidate.secondary_meets_limit,
                },
            })

        evidence_refs: List[Dict] = [{
            "source_id": request["case_id"],
            "detail": (
                f"{request['objective']} for {request['success_event']}; "
                f"budget {budget:g} USD; cutoff {request['as_of']}; "
                f"{request['secondary_metric']} limit "
                f"{request['secondary_operator']} {limit:g}%"
            ),
        }, {
            "source_id": request["campaign_id"],
            "detail": "Campaign brief defines the objective, qualifying outcome, and secondary constraint.",
        }]
        delivery_ids = set()
        for item in evidence:
            delivery = item["delivery"]
            delivery_ids.add(delivery["delivery_id"])
            evidence_refs.append({
                "source_id": delivery["delivery_id"],
                "detail": (
                    f"ad_{delivery['ad_id'].replace('ad_', '')} delivery in "
                    f"scope {delivery['scope_id']}; "
                    f"{delivery['spend_usd']:g} USD observed spend"
                ),
            })
            outcome = item["outcome"]
            if outcome["report_id"]:
                evidence_refs.append({
                    "source_id": outcome["report_id"],
                    "detail": (
                        f"{outcome['count']} confirmed qualifying outcomes"
                        if outcome["status"] == "confirmed"
                        else "Qualifying outcome evidence is pending"
                    ),
                })
            secondary = item["secondary"]
            if secondary["report_id"]:
                detail = (
                    f"{secondary['numerator']} of {secondary['denominator']} "
                    f"settled {request['secondary_metric']} observations"
                    if secondary["status"] == "confirmed"
                    else f"{request['secondary_metric']} is pending"
                )
                evidence_refs.append({
                    "source_id": secondary["report_id"],
                    "detail": detail,
                })

        creative_recommendations: List[Dict] = []
        comparisons: List[Dict] = []
        ab_rows = self.tools.comparisons(delivery_ids, request["as_of"])
        if ab_rows:
            grouped: Dict[str, List[Dict]] = {}
            for row in ab_rows:
                grouped.setdefault(row["comparison_id"], []).append(row)
            for comparison_id, arms in grouped.items():
                arm_ids = sorted({row["arm_id"] for row in arms})
                changed = sorted({
                    row["changed_element"] for row in arms
                    if row["changed_element"]
                })
                fixed = sorted({
                    value
                    for row in arms
                    if row["held_fixed"]
                    for value in str(row["held_fixed"]).split("|")
                    if value
                })
                comparisons.append({
                    "status": "analyzed",
                    "comparison_id": comparison_id,
                    "arms": arm_ids,
                    "varied": changed,
                    "held_fixed": fixed,
                    "finding": (
                        f"Completed comparison {comparison_id} is available by "
                        f"{request['as_of']}; inspect arm outcomes before changing the rollout."
                    ),
                })

        question = str(request["question"]).lower()
        if any(word in question for word in ("edit", "creative", "opening", "test", "new creative")):
            for candidate in allocations:
                ad = self.tools.ad_info(candidate["ad_variant_id"])
                if ad:
                    changed = "creative"
                    if ad.get("media_path") and str(ad["media_path"]).endswith(".mp4"):
                        changed = "video opening"
                    elif ad.get("ad_copy"):
                        changed = "headline or copy"
                    creative_recommendations.append({
                        "ad_variant_id": candidate["ad_variant_id"],
                        "element": changed,
                        "proposed_change": "Keep the currently supported ad creative; test only one isolated change before expanding spend.",
                        "reference": ad.get("ad_copy") or ad.get("media_path") or "",
                        "reason": "Recommendation is limited to evidence available by the cutoff.",
                        "source_id": candidate["ad_variant_id"],
                    })
        if any(word in question for word in ("test", "a/b", "ab ")) and not comparisons:
            comparisons.append({
                "status": "proposed",
                "comparison_id": None,
                "arms": ["current creative", "single proposed edit"],
                "varied": ["one isolated creative element"],
                "held_fixed": ["audience", "placement", "offer", "copy", "CTA", "spend"],
                "decision_rule": (
                    f"Switch only if the edit improves {request['success_event']} "
                    f"and {request['secondary_metric']} meets "
                    f"{request['secondary_operator']} {limit:g}%."
                ),
            })

        qualified = [c for c in candidates if c.secondary_meets_limit is True]
        if allocations:
            rationale = (
                f"Allocate {allocated:g} USD across confirmed eligible placements. "
                f"The plan optimizes {request['objective']} for "
                f"{request['success_event']} while requiring "
                f"{request['secondary_metric']} {request['secondary_operator']} "
                f"{limit:g}%."
            )
        else:
            rationale = (
                f"Leave the budget unallocated because no eligible placement has "
                f"confirmed qualifying outcomes within the "
                f"{request['secondary_metric']} limit."
            )

        return {
            "case_id": request["case_id"],
            "allocations_json": allocations,
            "unallocated_budget_usd": round(max(0.0, budget - allocated), 2),
            "decision_metrics_json": decision_metrics,
            "creative_recommendations_json": creative_recommendations,
            "comparisons_json": comparisons,
            "evidence_refs_json": evidence_refs,
            "rationale": rationale,
        }
