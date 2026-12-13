"""Deterministic allocation under evidence, currency, and placement constraints."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from models import Candidate, RequestConstraints


CENT = Decimal("0.01")
_SUPPORTED_OBJECTIVES = {
    "cost_per_outcome",
    "net_value",
    "max_confirmed_outcomes",
}
_SUPPORTED_OPERATORS = {"<=", ">=", "<", ">"}
_SUPPORTED_STATUSES = {"confirmed", "projected", "unavailable"}


def _candidate_key(candidate: Candidate) -> str:
    """Return a stable display key for one ad/scope candidate."""
    return f"{candidate.ad_variant_id}@{candidate.scope_id}"


def _decimal_issue(
    value: object,
    field: str,
    *,
    currency: bool = False,
    allow_negative: bool = False,
) -> Optional[str]:
    """Describe unsupported Decimal values without coercing floats or strings."""
    if not isinstance(value, Decimal):
        return f"{field} must be a Decimal"
    if not value.is_finite():
        return f"{field} must be finite"
    if not allow_negative and value < 0:
        return f"{field} must be non-negative"
    if currency:
        try:
            if value.quantize(CENT) != value:
                return f"{field} must have at most two decimal places"
        except InvalidOperation:
            return f"{field} is outside the supported currency range"
    return None


def _validate_constraints(constraints: RequestConstraints) -> None:
    """Validate global constraints before considering any candidate."""
    if constraints.objective not in _SUPPORTED_OBJECTIVES:
        raise ValueError(f"Unsupported objective: {constraints.objective!r}")
    issue = _decimal_issue(
        constraints.budget_usd, "budget_usd", currency=True
    )
    if issue:
        raise ValueError(issue)
    if not isinstance(constraints.secondary_metric, str) or not constraints.secondary_metric.strip():
        raise ValueError("secondary_metric must be a non-empty string")
    if constraints.secondary_operator not in _SUPPORTED_OPERATORS:
        raise ValueError(
            f"Unsupported secondary_operator: {constraints.secondary_operator!r}"
        )
    issue = _decimal_issue(
        constraints.secondary_limit, "secondary_limit"
    )
    if issue:
        raise ValueError(issue)
    if constraints.minimum_confirmed_outcomes is not None and (
        isinstance(constraints.minimum_confirmed_outcomes, bool)
        or not isinstance(constraints.minimum_confirmed_outcomes, int)
        or constraints.minimum_confirmed_outcomes < 0
    ):
        raise ValueError("minimum_confirmed_outcomes must be a non-negative integer")
    if constraints.max_placements is not None and (
        isinstance(constraints.max_placements, bool)
        or not isinstance(constraints.max_placements, int)
        or constraints.max_placements < 0
    ):
        raise ValueError("max_placements must be a non-negative integer")
    if constraints.full_block_amount_usd is not None:
        issue = _decimal_issue(
            constraints.full_block_amount_usd,
            "full_block_amount_usd",
            currency=True,
        )
        if issue:
            raise ValueError(issue)
        if constraints.full_block_amount_usd == 0:
            raise ValueError("full_block_amount_usd must be greater than zero")


def _cap_maps(
    candidates: Sequence[Candidate],
    attribute: str,
    *,
    group_by_ad: bool,
) -> Tuple[Dict[object, Optional[Decimal]], Dict[object, str]]:
    """Resolve shared caps; missing values cannot erase an evidenced cap."""
    values_by_key: Dict[object, List[Decimal]] = {}
    issues: Dict[object, str] = {}
    for candidate in candidates:
        key: object = (
            (candidate.ad_variant_id, candidate.scope_id)
            if group_by_ad else candidate.scope_id
        )
        value = getattr(candidate, attribute)
        if value is None:
            values_by_key.setdefault(key, [])
            continue
        issue = _decimal_issue(value, attribute, currency=True)
        if issue:
            issues[key] = f"invalid {attribute}: {issue}"
            continue
        values_by_key.setdefault(key, []).append(value)

    caps: Dict[object, Optional[Decimal]] = {}
    for key, values in values_by_key.items():
        if key in issues:
            continue
        unique_values = set(values)
        if len(unique_values) > 1:
            issues[key] = f"conflicting {attribute} evidence: {sorted(unique_values)}"
        else:
            caps[key] = next(iter(unique_values)) if unique_values else None
    return caps, issues


def _score(candidate: Candidate, objective: str) -> Optional[Decimal]:
    """Return the evidence-backed value used to rank the requested objective."""
    if candidate.allocation_value is not None:
        return candidate.allocation_value
    if objective == "max_confirmed_outcomes":
        if candidate.qualifying_outcomes is None:
            return None
        return Decimal(candidate.qualifying_outcomes)
    return candidate.primary_value


def _sort_value(candidate: Candidate, objective: str) -> Tuple[int, Decimal]:
    """Sort lower cost first and higher net value/outcomes first."""
    value = _score(candidate, objective)
    if value is None:
        return (1, Decimal("0"))
    if objective == "cost_per_outcome":
        return (0, value)
    if objective in {"net_value", "max_confirmed_outcomes"}:
        return (0, -value)
    raise ValueError(f"Unsupported objective: {objective}")


def _metric_issue(
    candidate: Candidate,
    constraints: RequestConstraints,
) -> Optional[str]:
    """Return a candidate-level rejection reason for malformed metric evidence."""
    key = _candidate_key(candidate)
    if not candidate.ad_variant_id or not candidate.scope_id:
        return "candidate must have non-empty ad_variant_id and scope_id"
    if candidate.outcome_status != "confirmed":
        return f"qualifying outcome evidence is {candidate.outcome_status}"
    if (
        isinstance(candidate.qualifying_outcomes, bool)
        or not isinstance(candidate.qualifying_outcomes, int)
        or candidate.qualifying_outcomes < 0
    ):
        return "confirmed qualifying outcome count is missing or invalid"
    if candidate.qualifying_outcomes == 0:
        return "no confirmed qualifying outcomes"
    if candidate.primary_status != "confirmed":
        return f"historical primary metric is {candidate.primary_status}"
    primary_issue = _decimal_issue(
        candidate.primary_value,
        f"{constraints.objective} primary value",
        currency=constraints.objective == "net_value",
        allow_negative=constraints.objective == "net_value",
    )
    if primary_issue or candidate.primary_value is None:
        return f"invalid primary metric: {primary_issue or 'value is missing'}"
    if constraints.objective == "max_confirmed_outcomes":
        if candidate.primary_value != Decimal(candidate.qualifying_outcomes):
            return (
                "max_confirmed_outcomes primary value does not match the "
                "confirmed outcome count"
            )
    if constraints.objective == "net_value" and candidate.primary_value <= 0:
        return "net value is not positive"
    if candidate.allocation_value_status not in _SUPPORTED_STATUSES:
        return f"unsupported allocation-value status {candidate.allocation_value_status!r}"
    if candidate.allocation_value is not None:
        score_issue = _decimal_issue(
            candidate.allocation_value,
            "allocation_value",
            currency=constraints.objective == "net_value",
            allow_negative=constraints.objective == "net_value",
        )
        if score_issue:
            return f"invalid allocation metric: {score_issue}"
        if candidate.allocation_value_status == "unavailable":
            return "allocation metric is marked unavailable"
        if candidate.allocation_value_status == "projected" and (
            constraints.objective not in {"net_value", "max_confirmed_outcomes"}
            or not constraints.project_block_outcomes
        ):
            return "projected allocation metric was not requested"
    elif constraints.project_block_outcomes and constraints.objective in {
        "net_value", "max_confirmed_outcomes"
    }:
        return "requested booking projection is unavailable"
    if (
        constraints.project_block_outcomes
        and candidate.allocation_value_status != "projected"
    ):
        return "requested booking projection is unavailable"

    if constraints.objective == "max_confirmed_outcomes":
        score = _score(candidate, constraints.objective)
        if score is None or score != score.to_integral_value():
            return "outcome ranking value must be a whole confirmed/projected count"
        if score <= 0:
            return "ranking outcome count is not positive"
    if constraints.objective == "net_value":
        score = _score(candidate, constraints.objective)
        if score is None:
            return "net-value ranking metric is unavailable"
        if score <= 0:
            return "net value is not positive"

    if candidate.secondary_status != "confirmed":
        return f"secondary evidence is {candidate.secondary_status}"
    if candidate.secondary_meets_limit is not True:
        return "secondary constraint is not established as passing"
    secondary_issue = _decimal_issue(
        candidate.secondary_value, "secondary_value"
    )
    if secondary_issue or candidate.secondary_value is None:
        return f"invalid secondary metric: {secondary_issue or 'value is missing'}"
    if candidate.secondary_value > Decimal("100"):
        return "secondary percentage exceeds 100"
    if constraints.secondary_operator == "<=":
        secondary_passes = candidate.secondary_value <= constraints.secondary_limit
    elif constraints.secondary_operator == ">=":
        secondary_passes = candidate.secondary_value >= constraints.secondary_limit
    elif constraints.secondary_operator == "<":
        secondary_passes = candidate.secondary_value < constraints.secondary_limit
    else:
        secondary_passes = candidate.secondary_value > constraints.secondary_limit
    if not secondary_passes:
        return "secondary metric does not satisfy the request limit"

    if (
        constraints.minimum_confirmed_outcomes is not None
        and candidate.qualifying_outcomes < constraints.minimum_confirmed_outcomes
    ):
        return (
            f"confirmed outcomes {candidate.qualifying_outcomes} are below "
            f"the explicit minimum {constraints.minimum_confirmed_outcomes}"
        )
    return None


def allocate_budget(
    constraints: RequestConstraints,
    candidates: Sequence[Candidate],
) -> Tuple[List[Dict[str, object]], Dict[str, str]]:
    """Allocate to evidenced candidates and explain the final disposition of each."""
    _validate_constraints(constraints)
    ordered = sorted(
        candidates,
        key=lambda candidate: (
            candidate.ad_variant_id,
            candidate.scope_id,
            tuple(candidate.delivery_ids),
        ),
    )
    scope_caps, scope_cap_issues = _cap_maps(
        ordered, "scope_cap", group_by_ad=False
    )
    ad_caps, ad_cap_issues = _cap_maps(
        ordered, "ad_cap", group_by_ad=True
    )

    counts: Dict[str, int] = {}
    for candidate in ordered:
        key = _candidate_key(candidate)
        counts[key] = counts.get(key, 0) + 1

    reasons: Dict[str, str] = {}
    eligible: List[Candidate] = []
    for candidate in ordered:
        key = _candidate_key(candidate)
        ad_scope_key = (candidate.ad_variant_id, candidate.scope_id)
        if candidate.scope_id in scope_cap_issues:
            reasons[key] = (
                "rejected because " + scope_cap_issues[candidate.scope_id]
            )
        elif ad_scope_key in ad_cap_issues:
            reasons[key] = (
                "rejected because " + ad_cap_issues[ad_scope_key]
            )
        elif counts[key] > 1:
            reasons[key] = "duplicate candidate ad/scope pair; placement is ambiguous"
        else:
            issue = _metric_issue(candidate, constraints)
            if issue:
                reasons[key] = issue
            elif constraints.requires_full_block:
                amount = candidate.full_block_amount_usd
                block_issue = candidate.full_block_issue
                amount_issue = _decimal_issue(
                    amount,
                    "full_block_amount_usd",
                    currency=True,
                )
                if block_issue:
                    reasons[key] = f"full-block evidence is inconsistent: {block_issue}"
                elif amount is None:
                    reasons[key] = (
                        "full-block rule is explicit but no valid evidenced "
                        "full_block_amount_usd is available"
                    )
                elif amount_issue:
                    reasons[key] = f"invalid full-block amount: {amount_issue}"
                elif amount == 0:
                    reasons[key] = (
                        "full-block rule is explicit but no valid evidenced "
                        "full_block_amount_usd is available"
                    )
                elif amount > constraints.budget_usd:
                    reasons[key] = (
                        f"full block ${amount} exceeds request budget "
                        f"${constraints.budget_usd}"
                    )
                elif (
                    scope_caps.get(candidate.scope_id) is not None
                    and amount > scope_caps[candidate.scope_id]
                ):
                    reasons[key] = (
                        f"full block ${amount} exceeds scope cap "
                        f"${scope_caps[candidate.scope_id]}"
                    )
                elif (
                    ad_caps.get(ad_scope_key) is not None
                    and amount > ad_caps[ad_scope_key]
                ):
                    reasons[key] = (
                        f"full block ${amount} exceeds ad cap "
                        f"${ad_caps[ad_scope_key]}"
                    )
                else:
                    eligible.append(candidate)
            else:
                eligible.append(candidate)

    eligible.sort(key=lambda candidate: (
        *_sort_value(candidate, constraints.objective),
        candidate.ad_variant_id,
        candidate.scope_id,
    ))
    remaining = constraints.budget_usd
    scope_remaining = dict(scope_caps)
    ad_remaining = dict(ad_caps)
    allocations: List[Dict[str, object]] = []
    selected_count = 0

    for index, candidate in enumerate(eligible):
        key = _candidate_key(candidate)
        if (
            constraints.max_placements is not None
            and selected_count >= constraints.max_placements
        ):
            reasons[key] = (
                "eligible but not selected because the maximum placement count "
                f"({constraints.max_placements}) was reached"
            )
            continue
        if remaining <= 0:
            reasons[key] = "eligible but not selected because the request budget is exhausted"
            continue

        ad_scope_key = (candidate.ad_variant_id, candidate.scope_id)
        scope_left = scope_remaining.get(candidate.scope_id)
        ad_left = ad_remaining.get(ad_scope_key)
        limits = [remaining]
        if scope_left is not None:
            limits.append(scope_left)
        if ad_left is not None:
            limits.append(ad_left)
        available = min(limits)
        if available <= 0:
            reasons[key] = (
                "eligible but unable to receive funding because the applicable "
                "scope or ad cap is exhausted"
            )
            continue

        if constraints.requires_full_block:
            block_amount = candidate.full_block_amount_usd
            if block_amount is None:
                reasons[key] = "eligible but unable to receive funding without a full-block amount"
                continue
            if available < block_amount:
                reasons[key] = (
                    f"eligible but unable to receive funding: ${available} remains "
                    f"under the budget/caps, below the complete block amount ${block_amount}"
                )
                continue
            allocation_amount = block_amount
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
            ad_remaining[ad_scope_key] = ad_left - allocation_amount
        selected_count += 1
        score = _score(candidate, constraints.objective)
        score_label = (
            "projected" if candidate.allocation_value_status == "projected"
            else "confirmed"
        )
        reasons[key] = (
            f"selected for ${allocation_amount}: {score_label} "
            f"{constraints.objective} ranking value {score}"
        )

    return allocations, reasons
