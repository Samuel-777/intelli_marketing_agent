"""Isolated SQLite tests for DataTools resource safety and evidence cutoffs."""

import sqlite3
import sys
from decimal import Decimal
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tools as tools_module  # noqa: E402
from tools import DataTools  # noqa: E402


DATABASES = {
    "case_scopes.sqlite": """
        CREATE TABLE case_scopes (
            scope_id TEXT NOT NULL, case_id TEXT, country TEXT NOT NULL,
            region TEXT, audience TEXT NOT NULL, platform TEXT NOT NULL,
            channel TEXT NOT NULL, device TEXT, os TEXT, language TEXT,
            age_band TEXT, eligible INTEGER, max_spend_usd REAL
        )
    """,
    "ads.sqlite": """
        CREATE TABLE ads (
            ad_id TEXT NOT NULL, campaign_id TEXT NOT NULL, ad_copy TEXT,
            cta TEXT, media_path TEXT NOT NULL, ad_source TEXT NOT NULL,
            brand TEXT NOT NULL
        )
    """,
    "delivery_report.sqlite": """
        CREATE TABLE delivery_report (
            delivery_id TEXT NOT NULL, scope_id TEXT NOT NULL,
            delivery_date TEXT NOT NULL, impressions INTEGER NOT NULL,
            clicks INTEGER NOT NULL, interactions INTEGER, video_starts INTEGER,
            spend_usd REAL NOT NULL, ad_id TEXT NOT NULL
        )
    """,
    "outcome_reports.sqlite": """
        CREATE TABLE outcome_reports (
            report_id TEXT NOT NULL, delivery_id TEXT NOT NULL, event TEXT NOT NULL,
            stage TEXT NOT NULL, count INTEGER, reported_on TEXT NOT NULL,
            settles_on TEXT, measurement_definition TEXT
        )
    """,
    "secondary_reports.sqlite": """
        CREATE TABLE secondary_reports (
            report_id TEXT NOT NULL, delivery_id TEXT NOT NULL, metric TEXT NOT NULL,
            numerator INTEGER, denominator INTEGER, window_days INTEGER NOT NULL,
            reported_on TEXT NOT NULL, settles_on TEXT
        )
    """,
    "ad_limits.sqlite": """
        CREATE TABLE ad_limits (
            limit_id TEXT NOT NULL, scope_id TEXT NOT NULL, ad_id TEXT NOT NULL,
            max_spend_usd REAL, remaining_capacity INTEGER,
            effective_on TEXT NOT NULL, reported_on TEXT NOT NULL, reason TEXT NOT NULL
        )
    """,
    "ab_tests.sqlite": """
        CREATE TABLE ab_tests (
            comparison_id TEXT NOT NULL, arm_id TEXT NOT NULL, delivery_id TEXT NOT NULL,
            assignment_method TEXT NOT NULL, changed_element TEXT NOT NULL,
            held_fixed TEXT NOT NULL, reported_on TEXT
        )
    """,
    "video_segment_metrics.sqlite": """
        CREATE TABLE video_segment_metrics (
            segment_report_id TEXT NOT NULL, delivery_id TEXT NOT NULL,
            segment_start_ms INTEGER NOT NULL, segment_end_ms INTEGER NOT NULL,
            playbacks_at_start INTEGER NOT NULL, playbacks_at_end INTEGER NOT NULL,
            cta_clicks INTEGER, reported_on TEXT NOT NULL
        )
    """,
}


def create_databases(root: Path) -> Path:
    dataset = root / "dataset"
    dataset.mkdir(parents=True)
    for filename, schema in DATABASES.items():
        with sqlite3.connect(dataset / filename) as connection:
            connection.executescript(schema)
    return dataset


def seed_records(dataset: Path) -> None:
    with sqlite3.connect(dataset / "case_scopes.sqlite") as db:
        db.executemany(
            "INSERT INTO case_scopes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                ("scope_1", "case_1", "US", None, "audience", "web",
                 "feed", None, None, "en", None, 1, 200),
                ("scope_peer", None, "US", None, "peer", "web",
                 "feed", None, None, "en", None, 1, 200),
            ],
        )
    with sqlite3.connect(dataset / "ads.sqlite") as db:
        db.executemany(
            "INSERT INTO ads VALUES (?,?,?,?,?,?,?)",
            [
                ("ad_1", "campaign_1", "Copy one", "CTA", "", "campaign", "Brand"),
                ("ad_peer", "campaign_1", "Peer copy", "CTA", "", "peer", "Peer"),
            ],
        )
    with sqlite3.connect(dataset / "delivery_report.sqlite") as db:
        db.executemany(
            "INSERT INTO delivery_report VALUES (?,?,?,?,?,?,?,?,?)",
            [
                ("d1", "scope_1", "2026-01-03", 100, 10, None, None, 5, "ad_1"),
                ("d_future", "scope_1", "2026-01-12", 200, 20, None, None, 8, "ad_1"),
            ],
        )
    with sqlite3.connect(dataset / "outcome_reports.sqlite") as db:
        db.executemany(
            "INSERT INTO outcome_reports VALUES (?,?,?,?,?,?,?,?)",
            [
                ("o_old", "d1", "event_1", "outcome", 4, "2026-01-04", None, "old"),
                ("o_pending", "d1", "event_1", "outcome", 6,
                 "2026-01-06", "2026-01-09", "pending revision"),
                ("o_future", "d1", "event_1", "outcome", 9,
                 "2026-01-11", None, "after cutoff"),
                ("o_unavailable", "d2", "event_1", "outcome", None,
                 "2026-01-05", None, "missing count"),
                ("o_zero", "d3", "event_1", "outcome", 0,
                 "2026-01-05", None, "confirmed zero"),
            ],
        )
    with sqlite3.connect(dataset / "secondary_reports.sqlite") as db:
        db.executemany(
            "INSERT INTO secondary_reports VALUES (?,?,?,?,?,?,?,?)",
            [
                ("s_old", "d1", "rate_1", 1, 10, 7, "2026-01-04", None),
                ("s_pending", "d1", "rate_1", 2, 10, 7,
                 "2026-01-06", "2026-01-09"),
                ("s_future", "d1", "rate_1", 3, 10, 7,
                 "2026-01-11", None),
                ("s_zero_den", "d2", "rate_1", 1, 0, 7, "2026-01-05", None),
                ("s_missing", "d3", "rate_1", None, 10, 7, "2026-01-05", None),
            ],
        )
    with sqlite3.connect(dataset / "ad_limits.sqlite") as db:
        db.executemany(
            "INSERT INTO ad_limits VALUES (?,?,?,?,?,?,?,?)",
            [
                ("l_old", "scope_1", "ad_1", 100, None,
                 "2026-01-01", "2026-01-01", "old cap"),
                ("l_new", "scope_1", "ad_1", 80, None,
                 "2026-01-04", "2026-01-04", "latest cap"),
                ("l_future", "scope_1", "ad_1", 50, None,
                 "2026-01-10", "2026-01-10", "future cap"),
            ],
        )
    with sqlite3.connect(dataset / "ab_tests.sqlite") as db:
        db.executemany(
            "INSERT INTO ab_tests VALUES (?,?,?,?,?,?,?)",
            [
                ("cmp_1", "control", "d1", "random", "control", "same market", "2026-01-04"),
                ("cmp_1", "treatment", "d2", "random", "edit", "same market", "2026-01-06"),
                ("cmp_1", "late", "d3", "random", "later edit", "same market", "2026-01-11"),
            ],
        )
    with sqlite3.connect(dataset / "video_segment_metrics.sqlite") as db:
        db.executemany(
            "INSERT INTO video_segment_metrics VALUES (?,?,?,?,?,?,?,?)",
            [
                ("v_old", "d1", 0, 1000, 90, 20, 1, "2026-01-03"),
                ("v_new", "d1", 0, 1000, 95, 25, 2, "2026-01-05"),
                ("v_future", "d1", 0, 1000, 100, 30, 3, "2026-01-11"),
                ("v_second", "d1", 1000, 2000, 70, 10, 0, "2026-01-04"),
            ],
        )


@pytest.fixture
def data_root(tmp_path):
    dataset = create_databases(tmp_path)
    seed_records(dataset)
    return tmp_path


def test_read_connections_close_on_success_and_exception(data_root, monkeypatch):
    original_connect = sqlite3.connect
    connections = []

    class TrackingConnection(sqlite3.Connection):
        closed = False

        def close(self):
            self.closed = True
            super().close()

    def tracking_connect(*args, **kwargs):
        kwargs["factory"] = TrackingConnection
        connection = original_connect(*args, **kwargs)
        connections.append(connection)
        return connection

    monkeypatch.setattr(tools_module.sqlite3, "connect", tracking_connect)
    tools = DataTools(str(data_root))
    assert tools.case_scopes("case_1")
    assert connections[-1].closed

    with pytest.raises(RuntimeError, match="expected test failure"):
        with tools._connection("ads.sqlite"):
            raise RuntimeError("expected test failure")
    assert connections[-1].closed


def test_missing_database_raises_and_does_not_create_file(tmp_path):
    (tmp_path / "dataset").mkdir()
    tools = DataTools(str(tmp_path))
    with pytest.raises(FileNotFoundError, match="Required challenge database"):
        tools.case_scopes("case_1")
    assert not (tmp_path / "dataset" / "case_scopes.sqlite").exists()


def test_cached_lists_and_dicts_are_defensive_copies(data_root):
    tools = DataTools(str(data_root))
    scopes = tools.case_scopes("case_1")
    scopes[0]["scope_id"] = "corrupted"
    scopes.clear()
    assert tools.case_scopes("case_1")[0]["scope_id"] == "scope_1"

    ad = tools.ad_info("ad_1")
    ad["ad_copy"] = "corrupted"
    assert tools.ad_info("ad_1")["ad_copy"] == "Copy one"

    deliveries = tools.deliveries_for_scope("scope_1", "2026-01-05")
    deliveries[0]["delivery_id"] = "corrupted"
    assert tools.deliveries_for_scope("scope_1", "2026-01-05")[0]["delivery_id"] == "d1"


def test_list_and_tuple_comparison_inputs_share_safe_cached_results(data_root):
    tools = DataTools(str(data_root))
    by_list = tools.comparisons(["d1", "d2", "d1"], "2026-01-07")
    assert len(by_list) == 2
    by_list[0]["arm_id"] = "corrupted"
    assert tools.comparisons(("d2", "d1"), "2026-01-07")[0]["arm_id"] != "corrupted"
    assert tools.comparisons([], "2026-01-07") == []

    arms = tools.comparison_arms(["cmp_1"], "2026-01-07")
    assert [row["arm_id"] for row in arms] == ["control", "treatment"]
    arms[0]["arm_id"] = "corrupted"
    assert tools.comparison_arms(("cmp_1",), "2026-01-07")[0]["arm_id"] == "control"


def test_comparison_queries_batch_large_id_sets(data_root):
    ids = [f"delivery_{index}" for index in range(905)]
    with sqlite3.connect(data_root / "dataset" / "ab_tests.sqlite") as db:
        db.executemany(
            "INSERT INTO ab_tests VALUES (?,?,?,?,?,?,?)",
            [
                (f"cmp_{index}", "control", delivery_id, "random", "control",
                 "held fixed", "2026-01-04")
                for index, delivery_id in enumerate(ids)
            ],
        )
    assert len(DataTools(str(data_root)).comparisons(ids, "2026-01-07")) == 905


def test_cutoffs_exclude_later_deliveries_and_report_snapshots(data_root):
    tools = DataTools(str(data_root))
    assert [row["delivery_id"] for row in tools.deliveries_for_scope(
        "scope_1", "2026-01-05"
    )] == ["d1"]

    pending = tools.outcome_for_delivery("d1", "event_1", "2026-01-07")
    assert pending == {"count": None, "status": "pending", "report_id": "o_pending"}
    settled = tools.outcome_for_delivery("d1", "event_1", "2026-01-10")
    assert settled == {"count": 6, "status": "confirmed", "report_id": "o_pending"}
    unavailable = tools.outcome_for_delivery("d2", "event_1", "2026-01-10")
    assert unavailable["count"] is None and unavailable["status"] == "unavailable"
    confirmed_zero = tools.outcome_for_delivery("d3", "event_1", "2026-01-10")
    assert confirmed_zero["count"] == 0 and confirmed_zero["status"] == "confirmed"
    assert tools.outcome_for_delivery("missing", "event_1", "2026-01-10") == {
        "count": None, "status": "unavailable", "report_id": None
    }


def test_secondary_status_and_decimal_percentage_are_consistent(data_root):
    tools = DataTools(str(data_root))
    pending = tools.secondary_for_delivery("d1", "rate_1", "2026-01-07")
    assert pending["status"] == "pending" and pending["value"] is None
    settled = tools.secondary_for_delivery("d1", "rate_1", "2026-01-10")
    assert settled["status"] == "confirmed"
    assert settled["value"] == Decimal("20")
    assert settled["report_id"] == "s_pending"

    zero_denominator = tools.secondary_for_delivery("d2", "rate_1", "2026-01-10")
    assert zero_denominator["status"] == "unavailable"
    assert zero_denominator["value"] is None
    missing_count = tools.secondary_for_delivery("d3", "rate_1", "2026-01-10")
    assert missing_count["status"] == "unavailable"
    assert missing_count["value"] is None

    with sqlite3.connect(data_root / "dataset" / "secondary_reports.sqlite") as db:
        db.execute(
            "INSERT INTO secondary_reports VALUES (?,?,?,?,?,?,?,?)",
            ("s_fraction", "d_fraction", "rate_1", 1.5, 10, 7, "2026-01-05", None),
        )
    with pytest.raises(ValueError, match="numerator must be a non-negative integer"):
        tools.secondary_for_delivery("d_fraction", "rate_1", "2026-01-10")


def test_invalid_outcome_counts_are_rejected(data_root):
    with sqlite3.connect(data_root / "dataset" / "outcome_reports.sqlite") as db:
        db.execute(
            "INSERT INTO outcome_reports VALUES (?,?,?,?,?,?,?,?)",
            ("o_negative", "d_bad", "event_1", "outcome", -1, "2026-01-05", None, "bad"),
        )
    with pytest.raises(ValueError, match="count must be a non-negative integer"):
        DataTools(str(data_root)).outcome_for_delivery(
            "d_bad", "event_1", "2026-01-10"
        )


def test_ad_limits_select_latest_effective_record_and_keep_evidence_aligned(data_root):
    tools = DataTools(str(data_root))
    assert tools.ad_limit("scope_1", "ad_1", "2026-01-07") == Decimal("80")
    records = tools.ad_limit_records("scope_1", "ad_1", "2026-01-07")
    assert [row["limit_id"] for row in records] == ["l_new"]
    records[0]["reason"] = "corrupted"
    assert tools.ad_limit_records("scope_1", "ad_1", "2026-01-07")[0]["reason"] == "latest cap"
    assert tools.ad_limit("scope_1", "ad_1", "2026-01-03") == Decimal("100")


def test_ambiguous_ad_limits_and_negative_caps_are_rejected(data_root):
    with sqlite3.connect(data_root / "dataset" / "ad_limits.sqlite") as db:
        db.execute(
            "INSERT INTO ad_limits VALUES (?,?,?,?,?,?,?,?)",
            ("l_tie", "scope_1", "ad_1", 70, None,
             "2026-01-04", "2026-01-04", "conflicting same-date record"),
        )
    with pytest.raises(ValueError, match="ambiguous ad limit"):
        DataTools(str(data_root)).ad_limit("scope_1", "ad_1", "2026-01-07")

    with sqlite3.connect(data_root / "dataset" / "ad_limits.sqlite") as db:
        db.execute("DELETE FROM ad_limits WHERE limit_id='l_tie'")
        db.execute("UPDATE ad_limits SET max_spend_usd=-1 WHERE limit_id='l_new'")
    with pytest.raises(ValueError, match="finite and non-negative"):
        DataTools(str(data_root)).ad_limit("scope_1", "ad_1", "2026-01-07")


def test_ab_cutoff_excludes_late_assignments_and_null_reporting_dates(data_root):
    with sqlite3.connect(data_root / "dataset" / "ab_tests.sqlite") as db:
        db.execute(
            "INSERT INTO ab_tests VALUES (?,?,?,?,?,?,?)",
            ("cmp_1", "unknown_date", "d4", "random", "unknown date",
             "held fixed", None),
        )
    tools = DataTools(str(data_root))
    rows = tools.comparison_arms(["cmp_1"], "2026-01-07")
    assert [row["arm_id"] for row in rows] == ["control", "treatment"]
    selected = tools.comparisons(["d1", "d2", "d3", "d4"], "2026-01-07")
    assert all(row["reported_on"] is not None for row in selected)
    assert all(row["arm_id"] != "late" for row in selected)


def test_video_segments_choose_latest_cutoff_valid_revision(data_root):
    tools = DataTools(str(data_root))
    segments = tools.video_segments("d1", "2026-01-07")
    assert [row["segment_report_id"] for row in segments] == ["v_new", "v_second"]
    assert len({(row["segment_start_ms"], row["segment_end_ms"]) for row in segments}) == 2
    segments[0]["cta_clicks"] = 999
    assert tools.video_segments("d1", "2026-01-07")[0]["cta_clicks"] == 2


def test_brief_lookup_maps_ids_once_and_missing_brief_is_empty(tmp_path):
    create_databases(tmp_path)
    briefs = tmp_path / "dataset" / "campaign_briefs"
    briefs.mkdir()
    (briefs / "brand-one.md").write_text(
        "# Brand\n\n- **Campaign ID** `campaign_1`\n", encoding="utf-8"
    )
    (briefs / "brand-ten.md").write_text(
        "# Brand Ten\n\n- **Campaign ID** `campaign_10`\n", encoding="utf-8"
    )
    tools = DataTools(str(tmp_path))
    assert "campaign_1" in tools.read_brief("campaign_1")
    assert "Brand Ten" in tools.read_brief("campaign_10")
    assert tools.read_brief("campaign_missing") == ""
    with pytest.raises(ValueError, match="campaign_id"):
        tools.read_brief("")


def test_invalid_dates_and_empty_identifiers_fail_clearly(data_root):
    tools = DataTools(str(data_root))
    with pytest.raises(ValueError, match="as_of"):
        tools.deliveries_for_scope("scope_1", "2026-02-30")
    with pytest.raises(ValueError, match="YYYY-MM-DD"):
        tools.outcome_for_delivery("d1", "event_1", "2026-01-07T00:00:00")
    with pytest.raises(ValueError, match="scope_id"):
        tools.deliveries_for_scope("", "2026-01-07")
    with pytest.raises(ValueError, match="delivery_id"):
        tools.delivery_by_id("")


def test_database_record_dates_are_rejected_when_malformed(data_root):
    with sqlite3.connect(data_root / "dataset" / "delivery_report.sqlite") as db:
        db.execute(
            "INSERT INTO delivery_report VALUES (?,?,?,?,?,?,?,?,?)",
            ("d_bad_date", "scope_1", "2026-00-03", 1, 1, None, None, 1, "ad_1"),
        )
    with pytest.raises(ValueError, match="delivery_date"):
        DataTools(str(data_root)).deliveries_for_scope("scope_1", "2026-01-07")

