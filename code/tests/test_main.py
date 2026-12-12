"""Focused tests for output contract validation and exact money handling."""

import csv
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import (  # noqa: E402
    OUTPUT_COLUMNS,
    compact_json,
    save_output_atomic,
    validate_plan,
    validate_request_ids,
    validate_template,
)


def valid_request(case_id="case_test"):
    return {"case_id": case_id, "budget_usd": "10.00"}


def valid_plan(case_id="case_test"):
    return {
        "case_id": case_id,
        "allocations_json": [{
            "ad_variant_id": "ad_1",
            "scope": {"scope_id": "scope_1"},
            "allocation_usd": 3.4,
        }],
        "unallocated_budget_usd": 6.6,
        "decision_metrics_json": [{
            "ad_variant_id": "ad_1",
            "scope": {"scope_id": "scope_1"},
            "primary": {
                "name": "cost_per_outcome",
                "value": 4.25,
                "unit": "USD",
                "status": "confirmed",
            },
            "secondary": {
                "name": "return_rate",
                "value": 5.0,
                "unit": "percent",
                "status": "confirmed",
                "operator": "<=",
                "limit": 10,
                "meets_limit": True,
            },
        }],
        "creative_recommendations_json": [],
        "comparisons_json": [],
        "evidence_refs_json": [{"source_id": "delivery_1", "detail": "Historical result"}],
        "rationale": "Fund the supported placement.",
    }


def test_template_requires_exact_contract_header(tmp_path):
    template = tmp_path / "output.csv"
    template.write_text(",".join(OUTPUT_COLUMNS) + "\n", encoding="utf-8")
    assert validate_template(template) == OUTPUT_COLUMNS

    template.write_text("case_id,wrong_column\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected"):
        validate_template(template)


def test_request_case_ids_must_be_unique():
    with pytest.raises(ValueError, match="duplicate case_id"):
        validate_request_ids([valid_request(), valid_request()])


def test_plan_budget_uses_decimal_and_nested_json_is_validated():
    plan = validate_plan(valid_plan(), valid_request())
    assert plan["allocations_json"][0]["allocation_usd"] == Decimal("3.4")
    assert plan["unallocated_budget_usd"] == Decimal("6.6")
    assert compact_json([{"allocation_usd": Decimal("3.40")}]) == (
        '[{"allocation_usd":3.40}]'
    )


def test_plan_rejects_bad_nested_field_and_budget_overrun():
    plan = valid_plan()
    plan["allocations_json"][0]["scope"] = {"scope_id": ""}
    with pytest.raises(ValueError, match="allocations_json\\[0\\].scope.scope_id"):
        validate_plan(plan, valid_request())

    plan = valid_plan()
    plan["allocations_json"][0]["allocation_usd"] = 10.01
    with pytest.raises(ValueError, match="exceeds budget_usd"):
        validate_plan(plan, valid_request())


def test_atomic_writer_emits_contract_header_and_no_temp_file(tmp_path):
    request = valid_request()
    plan = validate_plan(valid_plan(), request)
    output = tmp_path / "output.csv"
    save_output_atomic(output, OUTPUT_COLUMNS, [request], {request["case_id"]: plan})

    with output.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert list(rows[0]) == OUTPUT_COLUMNS
    assert rows[0]["allocations_json"] == '[{"ad_variant_id":"ad_1","scope":{"scope_id":"scope_1"},"allocation_usd":3.4}]'
    assert list(tmp_path.iterdir()) == [output]
