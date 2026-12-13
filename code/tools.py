import csv
import os
import sqlite3
from functools import lru_cache
from decimal import Decimal
from typing import Dict, Iterable, List


class DataTools:
    def __init__(self, root: str):
        self.root = root
        self.dataset = os.path.join(root, "dataset")

    def connect(self, name: str) -> sqlite3.Connection:
        connection = sqlite3.connect(os.path.join(self.dataset, name))
        connection.row_factory = sqlite3.Row
        return connection

    def load_requests(self, path: str) -> List[Dict]:
        with open(path, "r", encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def read_brief(self, campaign_id: str) -> str:
        brief_dir = os.path.join(self.dataset, "campaign_briefs")
        campaign_number = campaign_id.replace("campaign_", "")
        path = ""
        for name in os.listdir(brief_dir):
            candidate = os.path.join(brief_dir, name)
            if not os.path.isfile(candidate):
                continue
            with open(candidate, "r", encoding="utf-8") as handle:
                if "`" + campaign_id + "`" in handle.read():
                    path = candidate
                    break
        if not os.path.exists(path):
            return ""
        with open(path, "r", encoding="utf-8") as handle:
            return handle.read()

    @lru_cache(maxsize=2048)
    def case_scopes(self, case_id: str) -> List[Dict]:
        with self.connect("case_scopes.sqlite") as connection:
            rows = connection.execute(
                "SELECT * FROM case_scopes WHERE case_id=?",
                (case_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    @lru_cache(maxsize=4096)
    def ad_info(self, ad_id: str) -> Dict:
        with self.connect("ads.sqlite") as connection:
            row = connection.execute(
                "SELECT * FROM ads WHERE ad_id=?", (ad_id,)
            ).fetchone()
        return dict(row) if row else {}

    @lru_cache(maxsize=128)
    def campaign_ads(self, campaign_id: str) -> List[Dict]:
        with self.connect("ads.sqlite") as connection:
            rows = connection.execute(
                "SELECT * FROM ads WHERE campaign_id=? AND ad_source='campaign'",
                (campaign_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    @lru_cache(maxsize=8192)
    def deliveries_for_scope(self, scope_id: str, as_of: str) -> List[Dict]:
        with self.connect("delivery_report.sqlite") as connection:
            rows = connection.execute(
                "SELECT * FROM delivery_report "
                "WHERE scope_id=? AND delivery_date<=?",
                (scope_id, as_of),
            ).fetchall()
        return [dict(row) for row in rows]

    @lru_cache(maxsize=32768)
    def outcome_for_delivery(
        self, delivery_id: str, event: str, as_of: str
    ) -> Dict:
        with self.connect("outcome_reports.sqlite") as connection:
            row = connection.execute(
                "SELECT * FROM outcome_reports "
                "WHERE delivery_id=? AND event=? "
                "AND reported_on<=? "
                "ORDER BY reported_on DESC, report_id DESC LIMIT 1",
                (delivery_id, event, as_of),
            ).fetchone()
        if row is None:
            return {"count": None, "status": "unavailable", "report_id": None}
        if row["settles_on"] is not None and row["settles_on"] > as_of:
            return {"count": None, "status": "pending", "report_id": row["report_id"]}
        if row["count"] is None:
            return {"count": None, "status": "unavailable", "report_id": row["report_id"]}
        return {
            "count": int(row["count"]),
            "status": "confirmed",
            "report_id": row["report_id"],
        }

    @lru_cache(maxsize=32768)
    def secondary_for_delivery(
        self, delivery_id: str, metric: str, as_of: str
    ) -> Dict:
        with self.connect("secondary_reports.sqlite") as connection:
            row = connection.execute(
                "SELECT * FROM secondary_reports "
                "WHERE delivery_id=? AND metric=? "
                "AND reported_on<=? "
                "ORDER BY reported_on DESC, report_id DESC LIMIT 1",
                (delivery_id, metric, as_of),
            ).fetchone()
        if row is None:
            return {
                "numerator": None,
                "denominator": None,
                "value": None,
                "status": "unavailable",
                "report_id": None,
            }
        if row["settles_on"] is not None and row["settles_on"] > as_of:
            return {
                "numerator": None,
                "denominator": row["denominator"],
                "value": None,
                "status": "pending",
                "report_id": row["report_id"],
            }
        numerator = row["numerator"]
        denominator = row["denominator"]
        if numerator is None or denominator is None or int(denominator) <= 0:
            return {
                "numerator": numerator,
                "denominator": denominator,
                "value": None,
                "status": "unavailable",
                "report_id": row["report_id"],
            }
        value = Decimal(100) * Decimal(int(numerator)) / Decimal(int(denominator))
        return {
            "numerator": int(numerator),
            "denominator": int(denominator),
            "value": value,
            "status": "confirmed",
            "report_id": row["report_id"],
        }

    @lru_cache(maxsize=32768)
    def ad_limit(self, scope_id: str, ad_id: str, as_of: str):
        records = self.ad_limit_records(scope_id, ad_id, as_of)
        if not records:
            return None
        caps = [
            Decimal(str(row["max_spend_usd"]))
            for row in records
            if row["max_spend_usd"] is not None
        ]
        return min(caps) if caps else None

    @lru_cache(maxsize=32768)
    def ad_limit_records(self, scope_id: str, ad_id: str, as_of: str) -> List[Dict]:
        with self.connect("ad_limits.sqlite") as connection:
            rows = connection.execute(
                "SELECT * FROM ad_limits "
                "WHERE scope_id=? AND ad_id=? "
                "AND effective_on<=? "
                "AND reported_on<=? "
                "ORDER BY effective_on DESC, reported_on DESC, limit_id DESC",
                (scope_id, ad_id, as_of, as_of),
            ).fetchall()
        if not rows:
            return []
        latest_effective = rows[0]["effective_on"]
        latest_rows = [row for row in rows if row["effective_on"] == latest_effective]
        return [dict(row) for row in latest_rows]

    @lru_cache(maxsize=256)
    def comparisons(self, delivery_ids: Iterable[str], as_of: str) -> List[Dict]:
        ids = list(delivery_ids)
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        with self.connect("ab_tests.sqlite") as connection:
            rows = connection.execute(
                "SELECT * FROM ab_tests "
                "WHERE delivery_id IN (" + placeholders + ") "
                "AND (reported_on IS NULL OR reported_on<=?) "
                "ORDER BY comparison_id, arm_id",
                ids + [as_of],
            ).fetchall()
        return [dict(row) for row in rows]

    def comparison_arms(self, comparison_ids: Iterable[str], as_of: str) -> List[Dict]:
        """Retrieve all arm assignments for selected tests known by the cutoff."""
        ids = sorted(set(comparison_ids))
        if not ids:
            return []
        placeholders = ",".join("?" for _ in ids)
        with self.connect("ab_tests.sqlite") as connection:
            rows = connection.execute(
                "SELECT * FROM ab_tests WHERE comparison_id IN ("
                + placeholders
                + ") AND reported_on<=? ORDER BY comparison_id, arm_id, delivery_id",
                ids + [as_of],
            ).fetchall()
        return [dict(row) for row in rows]

    @lru_cache(maxsize=32768)
    def delivery_by_id(self, delivery_id: str) -> Dict:
        with self.connect("delivery_report.sqlite") as connection:
            row = connection.execute(
                "SELECT * FROM delivery_report WHERE delivery_id=?",
                (delivery_id,),
            ).fetchone()
        return dict(row) if row else {}

    @lru_cache(maxsize=32768)
    def video_segments(self, delivery_id: str, as_of: str) -> List[Dict]:
        with self.connect("video_segment_metrics.sqlite") as connection:
            rows = connection.execute(
                "SELECT * FROM video_segment_metrics "
                "WHERE delivery_id=? AND reported_on<=? "
                "ORDER BY segment_start_ms",
                (delivery_id, as_of),
            ).fetchall()
        return [dict(row) for row in rows]
