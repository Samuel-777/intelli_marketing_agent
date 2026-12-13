"""Regression tests for cutoff status, aggregation, allocation, tests, and media."""

import sqlite3
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from budget_optimizer import allocate_budget  # noqa: E402
from comparison_analyzer import analyze_comparisons  # noqa: E402
from media_analyzer import MediaAnalyzer  # noqa: E402
from metrics import aggregate_candidates  # noqa: E402
from models import Candidate, RequestConstraints  # noqa: E402
from request_interpreter import RequestInterpreter  # noqa: E402
from tools import DataTools  # noqa: E402


def create_fixture_databases(root: Path) -> None:
    dataset = root / "dataset"
    dataset.mkdir(parents=True)
    schemas = {
        "ads.sqlite": """
            CREATE TABLE ads (
                ad_id TEXT, campaign_id TEXT, ad_copy TEXT, cta TEXT,
                media_path TEXT, ad_source TEXT, brand TEXT
            )
        """,
        "case_scopes.sqlite": """
            CREATE TABLE case_scopes (
                scope_id TEXT, case_id TEXT, country TEXT, region TEXT,
                audience TEXT, platform TEXT, channel TEXT, device TEXT,
                os TEXT, language TEXT, age_band TEXT, eligible INTEGER,
                max_spend_usd REAL
            )
        """,
        "delivery_report.sqlite": """
            CREATE TABLE delivery_report (
                delivery_id TEXT, scope_id TEXT, delivery_date TEXT,
                impressions INTEGER, clicks INTEGER, interactions INTEGER,
                video_starts INTEGER, spend_usd REAL, ad_id TEXT
            )
        """,
        "outcome_reports.sqlite": """
            CREATE TABLE outcome_reports (
                report_id TEXT, delivery_id TEXT, event TEXT, stage TEXT,
                count INTEGER, reported_on TEXT, settles_on TEXT,
                measurement_definition TEXT
            )
        """,
        "secondary_reports.sqlite": """
            CREATE TABLE secondary_reports (
                report_id TEXT, delivery_id TEXT, metric TEXT, numerator INTEGER,
                denominator INTEGER, window_days INTEGER, reported_on TEXT,
                settles_on TEXT
            )
        """,
        "ad_limits.sqlite": """
            CREATE TABLE ad_limits (
                limit_id TEXT, scope_id TEXT, ad_id TEXT, max_spend_usd REAL,
                remaining_capacity INTEGER, effective_on TEXT, reported_on TEXT,
                reason TEXT
            )
        """,
        "ab_tests.sqlite": """
            CREATE TABLE ab_tests (
                comparison_id TEXT, arm_id TEXT, delivery_id TEXT,
                assignment_method TEXT, changed_element TEXT, held_fixed TEXT,
                reported_on TEXT
            )
        """,
        "video_segment_metrics.sqlite": """
            CREATE TABLE video_segment_metrics (
                segment_report_id TEXT, delivery_id TEXT, segment_start_ms INTEGER,
                segment_end_ms INTEGER, playbacks_at_start INTEGER,
                playbacks_at_end INTEGER, cta_clicks INTEGER, reported_on TEXT
            )
        """,
    }
    for name, schema in schemas.items():
        with sqlite3.connect(dataset / name) as connection:
            connection.executescript(schema)


def seed_basic_data(root: Path, *, clicks=100) -> None:
    dataset = root / "dataset"
    with sqlite3.connect(dataset / "ads.sqlite") as db:
        db.execute(
            "INSERT INTO ads VALUES (?,?,?,?,?,?,?)",
            ("ad_1", "campaign_1", "Test ad copy", "Shop now", "", "campaign", "Brand"),
        )
    with sqlite3.connect(dataset / "case_scopes.sqlite") as db:
        db.execute(
            "INSERT INTO case_scopes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("scope_1", "case_1", "US", "Boston", "audience", "Facebook",
             "feed", "mobile", "iOS", "en", "18+", 1, 100),
        )
    with sqlite3.connect(dataset / "delivery_report.sqlite") as db:
        for delivery_id, date, spend in (("d1", "2026-01-01", 10), ("d2", "2026-01-02", 20)):
            db.execute(
                "INSERT INTO delivery_report VALUES (?,?,?,?,?,?,?,?,?)",
                (delivery_id, "scope_1", date, clicks * 2, clicks, None,
                 None, spend, "ad_1"),
            )
    with sqlite3.connect(dataset / "outcome_reports.sqlite") as db:
        db.executemany(
            "INSERT INTO outcome_reports VALUES (?,?,?,?,?,?,?,?)",
            [
                ("o1-old", "d1", "event_1", "outcome", 2, "2026-01-01", None, "old"),
                ("o1-new", "d1", "event_1", "outcome", 3, "2026-01-03", None, "latest"),
                ("o2", "d2", "event_1", "outcome", 0, "2026-01-03", None, "confirmed zero"),
                ("o3", "d3", "event_1", "outcome", None, "2026-01-03", "2026-01-06", "pending"),
            ],
        )
    with sqlite3.connect(dataset / "secondary_reports.sqlite") as db:
        db.executemany(
            "INSERT INTO secondary_reports VALUES (?,?,?,?,?,?,?,?)",
            [
                ("s1", "d1", "rate_1", 1, 10, 7, "2026-01-03", None),
                ("s2", "d2", "rate_1", 2, 20, 7, "2026-01-03", None),
            ],
        )
    with sqlite3.connect(dataset / "ad_limits.sqlite") as db:
        db.execute(
            "INSERT INTO ad_limits VALUES (?,?,?,?,?,?,?,?)",
            ("l1", "scope_1", "ad_1", 25, None, "2026-01-01", "2026-01-01", "signed cap"),
        )


def request_dict(objective="cost_per_outcome"):
    return {
        "case_id": "case_1",
        "campaign_id": "campaign_1",
        "question": "",
        "as_of": "2026-01-04",
        "budget_usd": "50",
        "objective": objective,
        "success_event": "event_1",
        "outcome_value_usd": "",
        "incentive_cost_usd": "",
        "secondary_metric": "rate_1",
        "secondary_operator": "<=",
        "secondary_limit_pct": "10",
    }


def constraints(objective="cost_per_outcome", **kwargs):
    values = {
        "objective": objective,
        "budget_usd": Decimal("50"),
        "secondary_metric": "rate_1",
        "secondary_operator": "<=",
        "secondary_limit": Decimal("10"),
    }
    values.update(kwargs)
    return RequestConstraints(**values)


def test_latest_outcome_snapshot_and_missing_or_pending_are_distinct(tmp_path):
    create_fixture_databases(tmp_path)
    seed_basic_data(tmp_path)
    tools = DataTools(str(tmp_path))

    latest = tools.outcome_for_delivery("d1", "event_1", "2026-01-04")
    assert latest == {"count": 3, "status": "confirmed", "report_id": "o1-new"}
    confirmed_zero = tools.outcome_for_delivery("d2", "event_1", "2026-01-04")
    assert confirmed_zero["count"] == 0
    assert confirmed_zero["status"] == "confirmed"
    pending = tools.outcome_for_delivery("d3", "event_1", "2026-01-04")
    assert pending["count"] is None
    assert pending["status"] == "pending"
    missing = tools.outcome_for_delivery("absent", "event_1", "2026-01-04")
    assert missing["count"] is None
    assert missing["status"] == "unavailable"


def test_repeated_delivery_rows_aggregate_counts_and_weighted_secondary_rates(tmp_path):
    create_fixture_databases(tmp_path)
    seed_basic_data(tmp_path)
    request = request_dict()
    candidates, evidence = aggregate_candidates(
        request, constraints(), DataTools(str(tmp_path))
    )
    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.delivery_ids == ["d1", "d2"]
    assert candidate.historical_spend == Decimal("30")
    assert candidate.qualifying_outcomes == 3
    assert candidate.primary_value == Decimal("10")
    assert candidate.secondary_numerator == 3
    assert candidate.secondary_denominator == 30
    assert candidate.secondary_value == Decimal("10")
    assert len(evidence) == 2


def test_net_value_is_absolute_contribution_after_spend(tmp_path):
    create_fixture_databases(tmp_path)
    seed_basic_data(tmp_path)
    request = request_dict("net_value")
    config = constraints(
        "net_value",
        unit_value_by_ad={"ad_1": Decimal("26")},
    )
    candidates, _ = aggregate_candidates(
        request, config, DataTools(str(tmp_path))
    )
    candidate = candidates[0]
    assert candidate.qualifying_outcomes == 3
    assert candidate.primary_value == Decimal("48")
    assert candidate.primary_status == "confirmed"
    assert candidate.allocation_value == Decimal("48")
    assert candidate.allocation_value_status == "confirmed"


def test_block_projection_is_separate_from_historical_primary_and_cap_checked(tmp_path):
    create_fixture_databases(tmp_path)
    seed_basic_data(tmp_path)
    request = request_dict("net_value")
    config = constraints(
        "net_value",
        budget_usd=Decimal("50"),
        requires_full_block=True,
        project_block_outcomes=True,
        full_block_amount_usd=Decimal("15"),
        unit_value_by_ad={"ad_1": Decimal("26"), "__incentive__": Decimal("2")},
    )
    candidates, _ = aggregate_candidates(
        request, config, DataTools(str(tmp_path))
    )
    candidate = candidates[0]
    assert candidate.primary_value == Decimal("42")
    assert candidate.primary_status == "confirmed"
    assert candidate.projected_outcomes == 1
    assert candidate.projected_net_value == Decimal("9")
    assert candidate.allocation_value == Decimal("9")
    assert candidate.allocation_value_status == "projected"
    assert candidate.full_block_amount_usd == Decimal("15")

    over_cap = constraints(
        "net_value",
        budget_usd=Decimal("150"),
        requires_full_block=True,
        project_block_outcomes=True,
        full_block_amount_usd=Decimal("101"),
        unit_value_by_ad={"ad_1": Decimal("26")},
    )
    candidates, _ = aggregate_candidates(
        request, over_cap, DataTools(str(tmp_path))
    )
    assert candidates[0].projected_outcomes is None
    assert candidates[0].allocation_value is None
    assert candidates[0].allocation_value_status == "unavailable"
    assert "scope cap" in candidates[0].full_block_issue


def test_partial_outcomes_are_not_exposed_as_complete_qualifying_count(tmp_path):
    create_fixture_databases(tmp_path)
    seed_basic_data(tmp_path)
    with sqlite3.connect(tmp_path / "dataset" / "outcome_reports.sqlite") as db:
        db.execute(
            "UPDATE outcome_reports SET settles_on='2026-01-06' "
            "WHERE delivery_id='d2' AND event='event_1'"
        )
    candidates, _ = aggregate_candidates(
        request_dict(), constraints(), DataTools(str(tmp_path))
    )
    candidate = candidates[0]
    assert candidate.outcome_status == "partial_window"
    assert candidate.qualifying_outcomes is None
    assert candidate.observed_confirmed_outcomes == 3
    assert candidate.primary_value is None


def test_duplicate_delivery_rows_are_not_double_counted(tmp_path):
    create_fixture_databases(tmp_path)
    seed_basic_data(tmp_path)
    with sqlite3.connect(tmp_path / "dataset" / "delivery_report.sqlite") as db:
        row = db.execute(
            "SELECT * FROM delivery_report WHERE delivery_id='d1'"
        ).fetchone()
        db.execute("INSERT INTO delivery_report VALUES (?,?,?,?,?,?,?,?,?)", row)
    candidates, _ = aggregate_candidates(
        request_dict(), constraints(), DataTools(str(tmp_path))
    )
    assert candidates[0].delivery_ids == ["d1", "d2"]
    assert candidates[0].historical_spend == Decimal("30")
    assert candidates[0].qualifying_outcomes == 3


def test_candidate_metrics_keep_primary_and_secondary_status_independent(tmp_path):
    create_fixture_databases(tmp_path)
    seed_basic_data(tmp_path)
    with sqlite3.connect(tmp_path / "dataset" / "secondary_reports.sqlite") as db:
        db.execute("DELETE FROM secondary_reports")
    candidates, _ = aggregate_candidates(
        request_dict(), constraints(), DataTools(str(tmp_path))
    )
    assert candidates[0].primary_status == "confirmed"
    assert candidates[0].secondary_status == "unavailable"
    assert candidates[0].secondary_meets_limit is None


def test_interpreter_validates_objective_and_extracts_ad_values_and_block_constraints():
    interpreter = RequestInterpreter()
    request = request_dict("net_value")
    request["question"] = (
        "The signed contribution terms are $22 per qualifying unit for ad_1; "
        "the booking is a full-budget alternative. Use at most one."
    )
    parsed = interpreter.interpret(request, ["ad_1"])
    assert parsed.unit_value_by_ad["ad_1"] == Decimal("22")
    assert parsed.requires_full_block is True
    assert parsed.max_placements == 1

    request["question"] = (
        "We can run one more $125 block. Compare the historical contribution."
    )
    parsed = interpreter.interpret(request, ["ad_1"])
    assert parsed.requires_full_block is True
    assert parsed.full_block_amount_usd == Decimal("125")
    assert parsed.project_block_outcomes is False

    request["objective"] = "clicks"
    with pytest.raises(ValueError, match="unsupported objective"):
        interpreter.interpret(request, ["ad_1"])


def test_budget_optimizer_respects_scope_ad_caps_and_confirmed_outcome_ranking():
    first = Candidate(
        ad_variant_id="ad_1",
        scope_id="scope_1",
        delivery_ids=["d1"],
        historical_spend=Decimal("10"),
        qualifying_outcomes=2,
        outcome_status="confirmed",
        outcome_report_ids=["o1"],
        primary_value=Decimal("2"),
        primary_status="confirmed",
        secondary_value=Decimal("5"),
        secondary_numerator=1,
        secondary_denominator=1,
        secondary_status="confirmed",
        secondary_report_ids=["s1"],
        secondary_meets_limit=True,
        scope_cap=Decimal("7"),
        ad_cap=Decimal("6"),
    )
    second = Candidate(
        ad_variant_id="ad_2",
        scope_id="scope_1",
        delivery_ids=["d2"],
        historical_spend=Decimal("10"),
        qualifying_outcomes=3,
        outcome_status="confirmed",
        outcome_report_ids=["o2"],
        primary_value=Decimal("3"),
        primary_status="confirmed",
        secondary_value=Decimal("5"),
        secondary_numerator=1,
        secondary_denominator=1,
        secondary_status="confirmed",
        secondary_report_ids=["s2"],
        secondary_meets_limit=True,
        scope_cap=Decimal("7"),
        ad_cap=Decimal("6"),
    )
    config = RequestConstraints(
        objective="max_confirmed_outcomes",
        budget_usd=Decimal("10"),
        secondary_metric="rate_1",
        secondary_operator="<=",
        secondary_limit=Decimal("10"),
    )
    allocations, _ = allocate_budget(config, [first, second])
    assert allocations[0]["ad_variant_id"] == "ad_2"
    assert sum(row["allocation_usd"] for row in allocations) == Decimal("7")


def test_full_block_projection_cannot_fractionally_allocate():
    candidate = Candidate(
        ad_variant_id="ad_1",
        scope_id="scope_1",
        delivery_ids=["d1"],
        historical_spend=Decimal("10"),
        qualifying_outcomes=2,
        outcome_status="confirmed",
        outcome_report_ids=["o1"],
        primary_value=Decimal("2"),
        primary_status="confirmed",
        secondary_value=Decimal("5"),
        secondary_numerator=1,
        secondary_denominator=1,
        secondary_status="confirmed",
        secondary_report_ids=["s1"],
        secondary_meets_limit=True,
        scope_cap=None,
        ad_cap=Decimal("15"),
    )
    config = RequestConstraints(
        objective="max_confirmed_outcomes",
        budget_usd=Decimal("10"),
        secondary_metric="rate_1",
        secondary_operator="<=",
        secondary_limit=Decimal("10"),
        requires_full_block=True,
    )
    allocations, _ = allocate_budget(config, [candidate])
    assert allocations == []


def test_completed_ab_test_reports_rates_ci_and_sample_adequacy(tmp_path):
    create_fixture_databases(tmp_path)
    seed_basic_data(tmp_path, clicks=100)
    with sqlite3.connect(tmp_path / "dataset" / "ab_tests.sqlite") as db:
        db.executemany(
            "INSERT INTO ab_tests VALUES (?,?,?,?,?,?,?)",
            [
                ("ab_1", "arm_a", "d1", "random", "control creative",
                 "same audience and placement", "2026-01-03"),
                ("ab_1", "arm_b", "d2", "random", "treatment creative",
                 "same audience and placement", "2026-01-03"),
            ],
        )
    result, report_ids = analyze_comparisons(
        request_dict(), constraints(), ["d1", "d2"], DataTools(str(tmp_path))
    )
    assert result[0]["status"] == "analyzed"
    assert result[0]["sample_adequacy"]["adequate"] is True
    assert len(result[0]["arm_results"]) == 2
    assert result[0]["arm_results"][0]["outcome_rate_ci_95"]
    assert report_ids


def test_near_threshold_ab_result_has_consistent_score_test_and_interval(tmp_path):
    create_fixture_databases(tmp_path)
    seed_basic_data(tmp_path, clicks=100)
    with sqlite3.connect(tmp_path / "dataset" / "delivery_report.sqlite") as db:
        db.execute("UPDATE delivery_report SET clicks=1659 WHERE delivery_id='d1'")
        db.execute("UPDATE delivery_report SET clicks=1576 WHERE delivery_id='d2'")
    with sqlite3.connect(tmp_path / "dataset" / "outcome_reports.sqlite") as db:
        db.execute("UPDATE outcome_reports SET count=51 WHERE report_id='o1-new'")
        db.execute("UPDATE outcome_reports SET count=69 WHERE report_id='o2'")
    with sqlite3.connect(tmp_path / "dataset" / "ab_tests.sqlite") as db:
        db.executemany(
            "INSERT INTO ab_tests VALUES (?,?,?,?,?,?,?)",
            [
                ("ab_1", "arm_a", "d1", "random", "control creative",
                 "same audience and placement", "2026-01-03"),
                ("ab_1", "arm_b", "d2", "random", "treatment creative",
                 "same audience and placement", "2026-01-03"),
            ],
        )

    result, _ = analyze_comparisons(
        request_dict(), constraints(), ["d1", "d2"], DataTools(str(tmp_path))
    )
    comparison = result[0]
    lower, upper = comparison["absolute_lift_ci_95"]
    significant = comparison["statistically_significant_at_0_05"]
    assert significant == (
        comparison["p_value_two_sided"] < 0.05 and (lower > 0 or upper < 0)
    )
    assert comparison["significance_test"] == "two-sided Fisher exact test"
    assert comparison["difference_interval"] == "95% Newcombe-Wilson interval"


def test_comparison_with_small_sample_is_inconclusive(tmp_path):
    create_fixture_databases(tmp_path)
    seed_basic_data(tmp_path, clicks=10)
    with sqlite3.connect(tmp_path / "dataset" / "ab_tests.sqlite") as db:
        db.executemany(
            "INSERT INTO ab_tests VALUES (?,?,?,?,?,?,?)",
            [
                ("ab_1", "arm_a", "d1", "random", "control",
                 "same audience", "2026-01-03"),
                ("ab_1", "arm_b", "d2", "random", "treatment",
                 "same audience", "2026-01-03"),
            ],
        )
    result, _ = analyze_comparisons(
        request_dict(), constraints(), ["d1", "d2"], DataTools(str(tmp_path))
    )
    assert result[0]["status"] == "inconclusive"
    assert result[0]["sample_adequacy"]["adequate"] is False


def test_media_analyzer_reports_missing_and_unreadable_assets(tmp_path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    analyzer = MediaAnalyzer(str(dataset))
    missing = analyzer.analyze_ad({"media_path": "media/missing.jpg"})
    assert missing["status"] == "missing"

    asset = dataset / "bad.jpg"
    asset.write_bytes(b"not an image")
    unreadable = analyzer.analyze_ad({"media_path": "bad.jpg"})
    assert unreadable["status"] == "unreadable"


def test_llm_client_without_credentials_does_not_make_calls(monkeypatch):
    from llm_client import LLMClient

    monkeypatch.setenv("ENABLE_LLM", "true")
    monkeypatch.setenv("ENABLE_VISION", "true")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    client = LLMClient()
    assert not client.enabled
    assert client.usage_report["model_calls"] == 0
    assert "not configured" in client.usage_report["status"]
