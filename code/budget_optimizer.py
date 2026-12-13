"""Deterministic, Decimal-based allocation under evidence and spend constraints."""

from __future__ import annotations

from decimal import Decimal, ROUND_DOWN
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from models import Candidate, RequestConstraints


CENT = Decimal("0.01")


def _sort_value(candidate: Candidate, objective: str) -> Tuple[int, Decimal]:
    value = candidate.primary_value
    if value is None:
        return (1, Decimal("0"))
    if objective == "cost_per_outcome":
        return (0, value)
    if objective in {"net_value", "max_confirmed_outcomes"}:
        return (0, -value)
    raise ValueError(f"Unsupported objective: {objective}")


def allocate_budget(
    constraints: RequestConstraints,
    candidates: Sequence[Candidate],
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Allocate only to fully evidenced candidates, respecting all known caps."""
    if constraints.objective not in {
        "cost_per_outcome", "net_value", "max_confirmed_outcomes"
    }:
        raise ValueError(f"Unsupported objective: {constraints.objective}")

    eligible: List[Candidate] = []
    reasons: Dict[str, str] = {}
    for candidate in candidates:
        key = f"{candidate.ad_variant_id}@{candidate.scope_id}"
        if candidate.outcome_status != "confirmed":
            reasons[key] = f"qualifying outcomes are {candidate.outcome_status}"
        elif candidate.qualifying_outcomes is None:
            reasons[key] = "qualifying outcome count is unavailable"
        elif candidate.secondary_status != "confirmed":
            reasons[key] = f"secondary evidence is {candidate.secondary_status}"
        elif candidate.secondary_meets_limit is not True:
            reasons[key] = "secondary constraint is not established as passing"
        elif candidate.primary_value is None:
            reasons[key] = f"primary metric is {candidate.primary_status}"
        elif candidate.qualifying_outcomes <= 0:
            reasons[key] = "no confirmed qualifying outcomes"
        elif constraints.objective == "net_value" and candidate.primary_value <= 0:
            reasons[key] = "net value per historical ad dollar is not positive"
        elif (
            constraints.minimum_confirmed_outcomes is not None
            and candidate.qualifying_outcomes < constraints.minimum_confirmed_outcomes
        ):
            reasons[key] = (
                f"confirmed outcomes {candidate.qualifying_outcomes} are below "
                f"the explicit minimum {constraints.minimum_confirmed_outcomes}"
            )
        elif constraints.requires_full_block and candidate.ad_cap is None:
            reasons[key] = "full-block rule is explicit but no block amount is evidenced"
        else:
            eligible.append(candidate)

    eligible.sort(key=lambda candidate: _sort_value(candidate, constraints.objective))
    remaining = constraints.budget_usd
    scope_remaining: Dict[str, Decimal | None] = {}
    ad_remaining: Dict[Tuple[str, str], Decimal | None] = {}
    allocations: List[Dict[str, Any]] = []
    selected_count = 0

    for candidate in eligible:
        if remaining <= 0:
            break
        if (
            constraints.max_placements is not None
            and selected_count >= constraints.max_placements
        ):
            break
        key = (candidate.ad_variant_id, candidate.scope_id)
        scope_left = scope_remaining.setdefault(
            candidate.scope_id, candidate.scope_cap
        )
        ad_left = ad_remaining.setdefault(key, candidate.ad_cap)
        limits = [remaining]
        if scope_left is not None:
            limits.append(scope_left)
        if ad_left is not None:
            limits.append(ad_left)
        available = min(limits).quantize(CENT, rounding=ROUND_DOWN)
        if available <= 0:
            reasons[f"{candidate.ad_variant_id}@{candidate.scope_id}"] = (
                "no remaining budget under the applicable scope/ad caps"
            )
            continue

        if constraints.requires_full_block:
            block_amount = candidate.ad_cap
            if block_amount is None or available < block_amount:
                reasons[f"{candidate.ad_variant_id}@{candidate.scope_id}"] = (
                    "available budget is insufficient for the evidenced complete block"
                )
                continue
            allocation_amount = block_amount.quantize(CENT, rounding=ROUND_DOWN)
        else:
            allocation_amount = available

        allocations.append({
            "ad_variant_id": candidate.ad_variant_id,
            "scope": {"scope_id": candidate.scope_id},
            "allocation_usd": allocation_amount,
        })
        remaining -= allocation_amount
        if scope_left is not None:
            scope_remaining[candidate.scope_id] = scope_left - allocation_amount
        if ad_left is not None:
            ad_remaining[key] = ad_left - allocation_amount
        selected_count += 1
        reasons[f"{candidate.ad_variant_id}@{candidate.scope_id}"] = (
            "selected: confirmed outcome, passing secondary constraint, and "
            "supported primary metric"
        )

    return allocations, reasons
