from decimal import Decimal
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from budget_optimizer import allocate_budget  # noqa: E402
from models import Candidate, RequestConstraints  # noqa: E402


def make_constraints(objective="max_confirmed_outcomes", **kwargs):
    values = {
        "objective": objective,
        "budget_usd": Decimal("50.00"),
        "secondary_metric": "return_rate",
        "secondary_operator": "<=",
        "secondary_limit": Decimal("10"),
    }
    values.update(kwargs)
    return RequestConstraints(**values)


def make_candidate(
    ad_id="ad_1",
    *,
    scope_id="scope_1",
    objective="max_confirmed_outcomes",
    value=5,
    outcomes=5,
    scope_cap=Decimal("50"),
    ad_cap=Decimal("50"),
    secondary_value=Decimal("5"),
    secondary_status="confirmed",
    secondary_meets=True,
    outcome_status="confirmed",
    primary_status="confirmed",
    allocation_value=None,
    allocation_value_status="confirmed",
    full_block_amount=None,
    **kwargs,
):
    return Candidate(
        ad_variant_id=ad_id,
        scope_id=scope_id,
        delivery_ids=[f"delivery_{ad_id}_{scope_id}"],
        historical_spend=Decimal("10"),
        qualifying_outcomes=outcomes,
        outcome_status=outcome_status,
        outcome_report_ids=[f"outcome_{ad_id}_{scope_id}"],
        primary_value=Decimal(str(value)) if value is not None else None,
        primary_status=primary_status,
        secondary_value=secondary_value,
        secondary_numerator=5,
        secondary_denominator=100,
        secondary_status=secondary_status,
        secondary_report_ids=[f"secondary_{ad_id}_{scope_id}"],
        secondary_meets_limit=secondary_meets,
        scope_cap=scope_cap,
        ad_cap=ad_cap,
        allocation_value=(
            Decimal(str(allocation_value))
            if allocation_value is not None else None
        ),
        allocation_value_status=allocation_value_status,
        full_block_amount_usd=(
            Decimal(str(full_block_amount))
            if full_block_amount is not None else None
        ),
        **kwargs,
    )


def test_cost_per_outcome_sorts_lowest_cost_first():
    candidates = [
        make_candidate("ad_2", objective="cost_per_outcome", value="7.5"),
        make_candidate("ad_1", objective="cost_per_outcome", value="4.25"),
    ]
    allocations, reasons = allocate_budget(
        make_constraints("cost_per_outcome"), candidates
    )
    assert allocations[0]["ad_variant_id"] == "ad_1"
    assert allocations[0]["allocation_usd"] == Decimal("50.00")
    assert "selected" in reasons["ad_1@scope_1"]


def test_net_value_sorts_highest_absolute_net_value_first():
    candidates = [
        make_candidate("ad_1", objective="net_value", value="8.00"),
        make_candidate("ad_2", objective="net_value", value="20.00"),
    ]
    allocations, _ = allocate_budget(make_constraints("net_value"), candidates)
    assert allocations[0]["ad_variant_id"] == "ad_2"


def test_confirmed_outcomes_rank_by_history_unless_projection_was_requested():
    candidates = [
        make_candidate("ad_1", value=8, outcomes=8, projected_outcomes=1),
        make_candidate("ad_2", value=5, outcomes=5, projected_outcomes=99),
    ]
    allocations, _ = allocate_budget(make_constraints(), candidates)
    assert allocations[0]["ad_variant_id"] == "ad_1"

    projected = [
        make_candidate(
            "ad_1", value=8, outcomes=8, allocation_value=5,
            allocation_value_status="projected",
        ),
        make_candidate(
            "ad_2", value=5, outcomes=5, allocation_value=12,
            allocation_value_status="projected",
        ),
    ]
    allocations, _ = allocate_budget(
        make_constraints(project_block_outcomes=True), projected
    )
    assert allocations[0]["ad_variant_id"] == "ad_2"


@pytest.mark.parametrize(
    "value, expected_reason",
    [
        (None, "invalid primary metric"),
        (Decimal("NaN"), "finite"),
        (Decimal("-1"), "non-negative"),
    ],
)
def test_missing_or_invalid_primary_values_are_rejected(value, expected_reason):
    candidate = make_candidate(
        objective="cost_per_outcome",
        value=value,
    )
    allocations, reasons = allocate_budget(
        make_constraints("cost_per_outcome"), [candidate]
    )
    assert allocations == []
    assert expected_reason in reasons["ad_1@scope_1"]


@pytest.mark.parametrize("status", ["pending", "unavailable", "partial_window"])
def test_nonconfirmed_outcomes_are_never_funded(status):
    candidate = make_candidate(outcome_status=status)
    allocations, reasons = allocate_budget(make_constraints(), [candidate])
    assert allocations == []
    assert status in reasons["ad_1@scope_1"]


@pytest.mark.parametrize(
    "status,value,meets,reason",
    [
        ("pending", None, None, "pending"),
        ("unavailable", None, None, "unavailable"),
        ("confirmed", Decimal("12"), False, "not established as passing"),
        ("confirmed", Decimal("12"), True, "does not satisfy"),
    ],
)
def test_missing_pending_or_failed_secondary_evidence_blocks_funding(
    status, value, meets, reason
):
    candidate = make_candidate(
        secondary_status=status,
        secondary_value=value,
        secondary_meets=meets,
    )
    allocations, reasons = allocate_budget(make_constraints(), [candidate])
    assert allocations == []
    assert reason in reasons["ad_1@scope_1"]


def test_conflicting_scope_caps_reject_all_candidates_in_that_scope():
    candidates = [
        make_candidate("ad_1", scope_cap=Decimal("40")),
        make_candidate("ad_2", scope_cap=Decimal("50")),
    ]
    allocations, reasons = allocate_budget(make_constraints(), candidates)
    assert allocations == []
    assert all("conflicting scope_cap" in reason for reason in reasons.values())


def test_conflicting_ad_caps_reject_ambiguous_ad_scope_pair():
    candidates = [
        make_candidate("ad_1", ad_cap=Decimal("40")),
        make_candidate("ad_1", ad_cap=Decimal("50")),
    ]
    allocations, reasons = allocate_budget(make_constraints(), candidates)
    assert allocations == []
    assert "conflicting ad_cap" in reasons["ad_1@scope_1"]


def test_missing_cap_does_not_override_an_evidenced_scope_cap():
    candidates = [
        make_candidate("ad_1", scope_cap=None, ad_cap=None),
        make_candidate("ad_2", scope_cap=Decimal("12"), ad_cap=None),
    ]
    allocations, reasons = allocate_budget(make_constraints(), candidates)
    assert sum(row["allocation_usd"] for row in allocations) == Decimal("12")
    assert "scope or ad cap is exhausted" in reasons["ad_2@scope_1"]


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("scope_cap", Decimal("-1"), "non-negative"),
        ("scope_cap", Decimal("1.234"), "two decimal places"),
        ("ad_cap", Decimal("NaN"), "finite"),
    ],
)
def test_invalid_candidate_caps_are_rejected(field, value, reason):
    candidate = make_candidate(**{field: value})
    allocations, reasons = allocate_budget(make_constraints(), [candidate])
    assert allocations == []
    assert reason in reasons["ad_1@scope_1"]


@pytest.mark.parametrize(
    "budget,reason",
    [
        (Decimal("-1"), "non-negative"),
        (Decimal("NaN"), "finite"),
        (Decimal("1.001"), "two decimal places"),
        (50.0, "Decimal"),
    ],
)
def test_invalid_budgets_are_rejected(budget, reason):
    with pytest.raises(ValueError, match=reason):
        allocate_budget(make_constraints(budget_usd=budget), [])


def test_zero_budget_is_valid_but_funds_nothing():
    candidate = make_candidate()
    allocations, reasons = allocate_budget(
        make_constraints(budget_usd=Decimal("0.00")), [candidate]
    )
    assert allocations == []
    assert "budget is exhausted" in reasons["ad_1@scope_1"]


@pytest.mark.parametrize(
    "placements,reason",
    [(-1, "non-negative integer"), (1.5, "non-negative integer")],
)
def test_invalid_maximum_placement_counts_are_rejected(placements, reason):
    with pytest.raises(ValueError, match=reason):
        allocate_budget(make_constraints(max_placements=placements), [])


def test_zero_maximum_placements_explains_every_eligible_candidate():
    allocations, reasons = allocate_budget(
        make_constraints(max_placements=0), [make_candidate()]
    )
    assert allocations == []
    assert "maximum placement count (0)" in reasons["ad_1@scope_1"]


def test_full_block_allocates_exact_amount_and_reconciles_budget_and_caps():
    candidate = make_candidate(
        scope_cap=Decimal("20.00"),
        ad_cap=Decimal("15.00"),
        full_block_amount=Decimal("15.00"),
    )
    constraints = make_constraints(
        budget_usd=Decimal("15.00"),
        requires_full_block=True,
    )
    allocations, _ = allocate_budget(constraints, [candidate])
    assert allocations == [{
        "ad_variant_id": "ad_1",
        "scope": {"scope_id": "scope_1"},
        "allocation_usd": Decimal("15.00"),
    }]
    assert constraints.budget_usd - sum(
        row["allocation_usd"] for row in allocations
    ) == Decimal("0.00")


def test_full_block_without_amount_or_with_insufficient_budget_is_not_funded():
    no_amount = make_candidate(full_block_amount=None)
    allocations, reasons = allocate_budget(
        make_constraints(requires_full_block=True), [no_amount]
    )
    assert allocations == []
    assert "no valid evidenced full_block_amount_usd" in reasons["ad_1@scope_1"]

    amount = make_candidate(full_block_amount=Decimal("15.00"))
    allocations, reasons = allocate_budget(
        make_constraints(
            budget_usd=Decimal("10.00"),
            requires_full_block=True,
        ),
        [amount],
    )
    assert allocations == []
    assert "exceeds request budget" in reasons["ad_1@scope_1"]


@pytest.mark.parametrize(
    "amount,reason",
    [
        (Decimal("-1"), "non-negative"),
        (Decimal("1.234"), "two decimal places"),
        (Decimal("NaN"), "finite"),
    ],
)
def test_invalid_full_block_amounts_are_not_rounded_or_funded(amount, reason):
    candidate = make_candidate(full_block_amount=amount)
    allocations, reasons = allocate_budget(
        make_constraints(requires_full_block=True), [candidate]
    )
    assert allocations == []
    assert reason in reasons["ad_1@scope_1"]


@pytest.mark.parametrize(
    "scope_cap,ad_cap,reason",
    [
        (Decimal("10"), Decimal("20"), "exceeds scope cap"),
        (Decimal("20"), Decimal("10"), "exceeds ad cap"),
    ],
)
def test_full_block_cannot_exceed_scope_or_ad_cap(scope_cap, ad_cap, reason):
    candidate = make_candidate(
        scope_cap=scope_cap,
        ad_cap=ad_cap,
        full_block_amount=Decimal("15.00"),
    )
    allocations, reasons = allocate_budget(
        make_constraints(requires_full_block=True), [candidate]
    )
    assert allocations == []
    assert reason in reasons["ad_1@scope_1"]


def test_shared_scope_cap_is_enforced_across_multiple_candidates():
    candidates = [
        make_candidate(
            "ad_1", value=10, outcomes=10, scope_cap=Decimal("10"),
            ad_cap=Decimal("8"),
        ),
        make_candidate(
            "ad_2", value=5, outcomes=5, scope_cap=Decimal("10"),
            ad_cap=Decimal("8"),
        ),
    ]
    allocations, _ = allocate_budget(
        make_constraints(budget_usd=Decimal("20")), candidates
    )
    assert [row["allocation_usd"] for row in allocations] == [
        Decimal("8"), Decimal("2")
    ]
    assert sum(row["allocation_usd"] for row in allocations) == Decimal("10")


def test_duplicate_ad_scope_candidates_are_rejected_as_ambiguous():
    candidates = [
        make_candidate("ad_1", ad_cap=Decimal("50")),
        make_candidate("ad_1", ad_cap=Decimal("50")),
    ]
    allocations, reasons = allocate_budget(make_constraints(), candidates)
    assert allocations == []
    assert "duplicate candidate" in reasons["ad_1@scope_1"]


def test_maximum_placements_and_budget_exhaustion_explain_every_candidate():
    candidates = [
        make_candidate("ad_1", value=10, outcomes=10, ad_cap=Decimal("10")),
        make_candidate("ad_2", value=9, outcomes=9, ad_cap=Decimal("10")),
        make_candidate("ad_3", value=8, outcomes=8, ad_cap=Decimal("10")),
    ]
    allocations, reasons = allocate_budget(
        make_constraints(budget_usd=Decimal("10"), max_placements=1),
        candidates,
    )
    assert len(allocations) == 1
    assert "selected for $10" in reasons["ad_1@scope_1"]
    assert "maximum placement count" in reasons["ad_2@scope_1"]
    assert "maximum placement count" in reasons["ad_3@scope_1"]

    allocations, reasons = allocate_budget(
        make_constraints(budget_usd=Decimal("10")), candidates
    )
    assert len(allocations) == 1
    assert "budget is exhausted" in reasons["ad_2@scope_1"]
    assert "budget is exhausted" in reasons["ad_3@scope_1"]


def test_equal_scores_have_deterministic_tie_breaking():
    candidates = [
        make_candidate("ad_b", value=5, outcomes=5, scope_id="scope_b"),
        make_candidate("ad_a", value=5, outcomes=5, scope_id="scope_a"),
    ]
    selected = []
    for ordering in (candidates, list(reversed(candidates))):
        allocations, _ = allocate_budget(
            make_constraints(budget_usd=Decimal("10")), ordering
        )
        selected.append(allocations[0]["ad_variant_id"])
    assert selected == ["ad_a", "ad_a"]


def test_projected_net_value_must_be_positive_for_a_booking():
    candidate = make_candidate(
        objective="net_value",
        value=Decimal("5.00"),
        allocation_value=Decimal("-1.00"),
        allocation_value_status="projected",
    )
    allocations, reasons = allocate_budget(
        make_constraints("net_value", project_block_outcomes=True),
        [candidate],
    )
    assert allocations == []
    assert "net value is not positive" in reasons["ad_1@scope_1"]
