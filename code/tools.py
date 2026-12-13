"""Validated, cutoff-aware access to the challenge SQLite databases and briefs."""

from __future__ import annotations

import csv
import re
import sqlite3
from contextlib import contextmanager
from datetime import date
from decimal import Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple


_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MAX_SQL_PARAMETERS = 900


def _validate_id(value: str, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    if value != value.strip():
        raise ValueError(f"{field} must not contain leading or trailing whitespace")
    return value


def _validate_date(value: str, field: str) -> str:
    if not isinstance(value, str) or not _DATE_PATTERN.fullmatch(value):
        raise ValueError(f"{field} must be a valid YYYY-MM-DD date")
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        raise ValueError(f"{field} must be a valid YYYY-MM-DD date; got {value!r}") from None
    if parsed.isoformat() != value:
        raise ValueError(f"{field} must be a valid YYYY-MM-DD date; got {value!r}")
    return value


def _record_date(value: object, field: str, record_id: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{record_id}: {field} must be a non-null YYYY-MM-DD date")
    try:
        return _validate_date(value, f"{record_id}.{field}")
    except ValueError as error:
        raise ValueError(str(error)) from error


def _nonnegative_integer(value: object, field: str, record_id: str) -> Optional[int]:
    if value is None:
        return None
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError(f"{record_id}: {field} must be a non-negative integer") from None
    if not number.is_finite() or number < 0 or number != number.to_integral_value():
        raise ValueError(f"{record_id}: {field} must be a non-negative integer")
    return int(number)


def _freeze_rows(rows: Sequence[sqlite3.Row]) -> Tuple[Tuple[Tuple[str, object], ...], ...]:
    return tuple(tuple(dict(row).items()) for row in rows)


def _thaw_rows(
    rows: Tuple[Tuple[Tuple[str, object], ...], ...]
) -> List[Dict[str, object]]:
    return [dict(row) for row in rows]


class DataTools:
    """Read the released challenge data without mutating databases or cached results."""

    def __init__(self, root: str):
        self.root = Path(root).resolve()
        self.dataset = self.root / "dataset"

    def connect(self, name: str) -> sqlite3.Connection:
        """Open an existing challenge database in read-only mode with Row results."""
        if not isinstance(name, str) or not name.strip():
            raise ValueError("database name must be a non-empty string")
        database_path = (self.dataset / name).resolve()
        try:
            database_path.relative_to(self.dataset.resolve())
        except ValueError:
            raise ValueError(f"database path must be inside {self.dataset}") from None
        if not database_path.is_file():
            raise FileNotFoundError(f"Required challenge database not found: {database_path}")
        try:
            connection = sqlite3.connect(database_path.as_uri() + "?mode=ro", uri=True)
        except sqlite3.Error as error:
            raise sqlite3.DatabaseError(
                f"Unable to open challenge database {database_path}: {error}"
            ) from error
        connection.row_factory = sqlite3.Row
        return connection

    @contextmanager
    def _connection(self, name: str) -> Iterator[sqlite3.Connection]:
        """Close a connection after transaction handling, including exceptional exits."""
        connection = self.connect(name)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    @staticmethod
    def _as_of(as_of: str) -> str:
        return _validate_date(as_of, "as_of")

    @staticmethod
    def _normalize_ids(values: Iterable[str], field: str) -> Tuple[str, ...]:
        if isinstance(values, (str, bytes)):
            raise ValueError(f"{field} must be an iterable of IDs, not a string")
        try:
            ids = tuple(sorted({_validate_id(value, field) for value in values}))
        except TypeError:
            raise ValueError(f"{field} must be an iterable of non-empty IDs") from None
        return ids

    def load_requests(self, path: str) -> List[Dict[str, str]]:
        """Load a request CSV without changing its values."""
        if not isinstance(path, str) or not path.strip():
            raise ValueError("request CSV path must be a non-empty string")
        with open(path, "r", encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))

    def read_brief(self, campaign_id: str) -> str:
        """Return the matching campaign brief, or an empty string when no match exists."""
        campaign_id = _validate_id(campaign_id, "campaign_id")
        index = dict(self._brief_index())
        path = index.get(campaign_id)
        if path is None:
            return ""
        try:
            return Path(path).read_text(encoding="utf-8-sig")
        except OSError as error:
            raise OSError(f"Unable to read brief for {campaign_id} at {path}: {error}") from error

    @lru_cache(maxsize=16)
    def _brief_index(self) -> Tuple[Tuple[str, str], ...]:
        brief_dir = self.dataset / "campaign_briefs"
        if not brief_dir.is_dir():
            raise FileNotFoundError(f"Campaign brief directory not found: {brief_dir}")
        index: Dict[str, str] = {}
        campaign_pattern = re.compile(r"(?<![A-Za-z0-9_])campaign_\d+(?![A-Za-z0-9_])")
        for path in sorted(brief_dir.glob("*.md")):
            content = path.read_text(encoding="utf-8-sig")
            campaign_ids = set(campaign_pattern.findall(content))
            for campaign_id in campaign_ids:
                if campaign_id in index and Path(index[campaign_id]) != path:
                    raise ValueError(
                        f"Multiple campaign briefs contain {campaign_id}: "
                        f"{index[campaign_id]} and {path}"
                    )
                index[campaign_id] = str(path)
        return tuple(sorted(index.items()))

    def case_scopes(self, case_id: str) -> List[Dict[str, object]]:
        """Return scopes explicitly assigned to a scored case."""
        case_id = _validate_id(case_id, "case_id")
        return _thaw_rows(self._case_scopes(case_id))

    @lru_cache(maxsize=2048)
    def _case_scopes(
        self, case_id: str
    ) -> Tuple[Tuple[Tuple[str, object], ...], ...]:
        with self._connection("case_scopes.sqlite") as connection:
            rows = connection.execute(
                "SELECT * FROM case_scopes WHERE case_id=? ORDER BY scope_id",
                (case_id,),
            ).fetchall()
        return _freeze_rows(rows)

    def ad_info(self, ad_id: str) -> Dict[str, object]:
        """Return one catalog record, or an empty mapping when the ad is absent."""
        ad_id = _validate_id(ad_id, "ad_id")
        values = self._ad_info(ad_id)
        return dict(values) if values is not None else {}

    @lru_cache(maxsize=4096)
    def _ad_info(self, ad_id: str) -> Optional[Tuple[Tuple[str, object], ...]]:
        with self._connection("ads.sqlite") as connection:
            row = connection.execute(
                "SELECT * FROM ads WHERE ad_id=?", (ad_id,)
            ).fetchone()
        return tuple(dict(row).items()) if row else None

    def campaign_ads(self, campaign_id: str) -> List[Dict[str, object]]:
        """Return campaign-source ads for one campaign, without peer ads."""
        campaign_id = _validate_id(campaign_id, "campaign_id")
        return _thaw_rows(self._campaign_ads(campaign_id))

    @lru_cache(maxsize=128)
    def _campaign_ads(
        self, campaign_id: str
    ) -> Tuple[Tuple[Tuple[str, object], ...], ...]:
        with self._connection("ads.sqlite") as connection:
            rows = connection.execute(
                "SELECT * FROM ads WHERE campaign_id=? AND ad_source='campaign' "
                "ORDER BY ad_id",
                (campaign_id,),
            ).fetchall()
        return _freeze_rows(rows)

    def deliveries_for_scope(
        self, scope_id: str, as_of: str
    ) -> List[Dict[str, object]]:
        """Return deliveries no later than the validated ISO-date cutoff."""
        scope_id = _validate_id(scope_id, "scope_id")
        as_of = self._as_of(as_of)
        return _thaw_rows(self._deliveries_for_scope(scope_id, as_of))

    @lru_cache(maxsize=8192)
    def _deliveries_for_scope(
        self, scope_id: str, as_of: str
    ) -> Tuple[Tuple[Tuple[str, object], ...], ...]:
        with self._connection("delivery_report.sqlite") as connection:
            rows = connection.execute(
                "SELECT * FROM delivery_report "
                "WHERE scope_id=? AND delivery_date<=? "
                "ORDER BY delivery_date, delivery_id",
                (scope_id, as_of),
            ).fetchall()
        frozen = _freeze_rows(rows)
        for row in (dict(items) for items in frozen):
            _record_date(row["delivery_date"], "delivery_date", str(row["delivery_id"]))
        return frozen

    def outcome_for_delivery(
        self, delivery_id: str, event: str, as_of: str
    ) -> Dict[str, object]:
        """Return the newest reported outcome snapshot and its evidence status."""
        delivery_id = _validate_id(delivery_id, "delivery_id")
        event = _validate_id(event, "event")
        as_of = self._as_of(as_of)
        return dict(self._outcome_for_delivery(delivery_id, event, as_of))

    @lru_cache(maxsize=32768)
    def _outcome_for_delivery(
        self, delivery_id: str, event: str, as_of: str
    ) -> Tuple[Tuple[str, object], ...]:
        with self._connection("outcome_reports.sqlite") as connection:
            row = connection.execute(
                "SELECT * FROM outcome_reports "
                "WHERE delivery_id=? AND event=? AND reported_on<=? "
                "ORDER BY reported_on DESC, report_id DESC LIMIT 1",
                (delivery_id, event, as_of),
            ).fetchone()
        if row is None:
            return (
                ("count", None),
                ("status", "unavailable"),
                ("report_id", None),
            )
        report_id = str(row["report_id"])
        _record_date(row["reported_on"], "reported_on", report_id)
        settles_on = row["settles_on"]
        if settles_on is not None:
            _record_date(settles_on, "settles_on", report_id)
            if settles_on > as_of:
                return (
                    ("count", None),
                    ("status", "pending"),
                    ("report_id", report_id),
                )
        count = _nonnegative_integer(row["count"], "count", report_id)
        status = "confirmed" if count is not None else "unavailable"
        return (
            ("count", count),
            ("status", status),
            ("report_id", report_id),
        )

    def secondary_for_delivery(
        self, delivery_id: str, metric: str, as_of: str
    ) -> Dict[str, object]:
        """Return the latest valid secondary counts and exact Decimal percentage."""
        delivery_id = _validate_id(delivery_id, "delivery_id")
        metric = _validate_id(metric, "metric")
        as_of = self._as_of(as_of)
        return dict(self._secondary_for_delivery(delivery_id, metric, as_of))

    @lru_cache(maxsize=32768)
    def _secondary_for_delivery(
        self, delivery_id: str, metric: str, as_of: str
    ) -> Tuple[Tuple[str, object], ...]:
        with self._connection("secondary_reports.sqlite") as connection:
            row = connection.execute(
                "SELECT * FROM secondary_reports "
                "WHERE delivery_id=? AND metric=? AND reported_on<=? "
                "ORDER BY reported_on DESC, report_id DESC LIMIT 1",
                (delivery_id, metric, as_of),
            ).fetchone()
        if row is None:
            return self._secondary_result(None, None, None, "unavailable", None)
        report_id = str(row["report_id"])
        _record_date(row["reported_on"], "reported_on", report_id)
        settles_on = row["settles_on"]
        if settles_on is not None:
            _record_date(settles_on, "settles_on", report_id)
            if settles_on > as_of:
                return self._secondary_result(None, None, None, "pending", report_id)

        numerator = _nonnegative_integer(row["numerator"], "numerator", report_id)
        denominator = _nonnegative_integer(row["denominator"], "denominator", report_id)
        if numerator is None or denominator is None or denominator == 0:
            return self._secondary_result(
                numerator, denominator, None, "unavailable", report_id
            )
        value = Decimal(100) * Decimal(numerator) / Decimal(denominator)
        return self._secondary_result(
            numerator, denominator, value, "confirmed", report_id
        )

    @staticmethod
    def _secondary_result(
        numerator: Optional[int],
        denominator: Optional[int],
        value: Optional[Decimal],
        status: str,
        report_id: Optional[str],
    ) -> Tuple[Tuple[str, object], ...]:
        return (
            ("numerator", numerator),
            ("denominator", denominator),
            ("value", value),
            ("status", status),
            ("report_id", report_id),
        )

    def ad_limit(self, scope_id: str, ad_id: str, as_of: str) -> Optional[Decimal]:
        """Return the monetary cap from the same latest applicable record as its evidence."""
        scope_id = _validate_id(scope_id, "scope_id")
        ad_id = _validate_id(ad_id, "ad_id")
        as_of = self._as_of(as_of)
        return self._ad_limit(scope_id, ad_id, as_of)[0]

    @lru_cache(maxsize=8192)
    def _ad_limit(
        self, scope_id: str, ad_id: str, as_of: str
    ) -> Tuple[Optional[Decimal], Tuple[Tuple[Tuple[str, object], ...], ...]]:
        with self._connection("ad_limits.sqlite") as connection:
            rows = connection.execute(
                "SELECT * FROM ad_limits "
                "WHERE scope_id=? AND ad_id=? AND effective_on<=? AND reported_on<=? "
                "ORDER BY effective_on DESC, reported_on DESC, limit_id DESC",
                (scope_id, ad_id, as_of, as_of),
            ).fetchall()
        if not rows:
            return None, ()
        selected = rows[0]
        limit_id = str(selected["limit_id"])
        _record_date(selected["effective_on"], "effective_on", limit_id)
        _record_date(selected["reported_on"], "reported_on", limit_id)
        tied = [
            row for row in rows
            if row["effective_on"] == selected["effective_on"]
            and row["reported_on"] == selected["reported_on"]
        ]
        if len(tied) > 1:
            raise ValueError(
                f"{scope_id}/{ad_id}: ambiguous ad limit records share effective_on "
                f"{selected['effective_on']} and reported_on {selected['reported_on']}"
            )
        raw_cap = selected["max_spend_usd"]
        cap: Optional[Decimal]
        if raw_cap is None:
            cap = None
        else:
            try:
                cap = Decimal(str(raw_cap))
            except (InvalidOperation, ValueError):
                raise ValueError(f"{limit_id}: max_spend_usd must be a valid decimal") from None
            if not cap.is_finite() or cap < 0:
                raise ValueError(
                    f"{limit_id}: max_spend_usd must be finite and non-negative"
                )
        return cap, _freeze_rows([selected])

    def ad_limit_records(
        self, scope_id: str, ad_id: str, as_of: str
    ) -> List[Dict[str, object]]:
        """Return the one latest effective, reported limit record used for the cap."""
        scope_id = _validate_id(scope_id, "scope_id")
        ad_id = _validate_id(ad_id, "ad_id")
        as_of = self._as_of(as_of)
        return _thaw_rows(self._ad_limit(scope_id, ad_id, as_of)[1])

    def comparisons(self, delivery_ids: Iterable[str], as_of: str) -> List[Dict[str, object]]:
        """Return unique comparison assignments attached to cutoff-valid deliveries."""
        ids = self._normalize_ids(delivery_ids, "delivery_ids")
        as_of = self._as_of(as_of)
        if not ids:
            return []
        return _thaw_rows(self._comparisons(ids, as_of))

    @lru_cache(maxsize=256)
    def _comparisons(
        self, delivery_ids: Tuple[str, ...], as_of: str
    ) -> Tuple[Tuple[Tuple[str, object], ...], ...]:
        results: List[sqlite3.Row] = []
        with self._connection("ab_tests.sqlite") as connection:
            for start in range(0, len(delivery_ids), _MAX_SQL_PARAMETERS):
                batch = delivery_ids[start:start + _MAX_SQL_PARAMETERS]
                placeholders = ",".join("?" for _ in batch)
                results.extend(connection.execute(
                    "SELECT DISTINCT * FROM ab_tests "
                    f"WHERE delivery_id IN ({placeholders}) AND reported_on<=? "
                    "ORDER BY comparison_id, arm_id, delivery_id",
                    batch + (as_of,),
                ).fetchall())
        return self._freeze_assignments(results)

    def comparison_arms(
        self, comparison_ids: Iterable[str], as_of: str
    ) -> List[Dict[str, object]]:
        """Return all unique arm assignments for selected tests known by the cutoff."""
        ids = self._normalize_ids(comparison_ids, "comparison_ids")
        as_of = self._as_of(as_of)
        if not ids:
            return []
        return _thaw_rows(self._comparison_arms(ids, as_of))

    @lru_cache(maxsize=256)
    def _comparison_arms(
        self, comparison_ids: Tuple[str, ...], as_of: str
    ) -> Tuple[Tuple[Tuple[str, object], ...], ...]:
        results: List[sqlite3.Row] = []
        with self._connection("ab_tests.sqlite") as connection:
            for start in range(0, len(comparison_ids), _MAX_SQL_PARAMETERS - 1):
                batch = comparison_ids[start:start + _MAX_SQL_PARAMETERS - 1]
                placeholders = ",".join("?" for _ in batch)
                results.extend(connection.execute(
                    "SELECT DISTINCT * FROM ab_tests "
                    f"WHERE comparison_id IN ({placeholders}) AND reported_on<=? "
                    "ORDER BY comparison_id, arm_id, delivery_id",
                    batch + (as_of,),
                ).fetchall())
        return self._freeze_assignments(results)

    @staticmethod
    def _freeze_assignments(
        rows: Sequence[sqlite3.Row],
    ) -> Tuple[Tuple[Tuple[str, object], ...], ...]:
        assignments: Dict[Tuple[object, object, object], Tuple[Tuple[str, object], ...]] = {}
        for row in rows:
            values = tuple(dict(row).items())
            record = dict(values)
            comparison_id = _validate_id(str(record["comparison_id"]), "comparison_id")
            arm_id = _validate_id(str(record["arm_id"]), "arm_id")
            delivery_id = _validate_id(str(record["delivery_id"]), "delivery_id")
            record_id = f"{comparison_id}/{arm_id}/{delivery_id}"
            _record_date(record["reported_on"], "reported_on", record_id)
            key = (comparison_id, arm_id, delivery_id)
            previous = assignments.get(key)
            if previous is not None and previous != values:
                raise ValueError(f"{record_id}: conflicting duplicate arm assignments")
            assignments[key] = values
        return tuple(assignments[key] for key in sorted(assignments))

    def delivery_by_id(self, delivery_id: str) -> Dict[str, object]:
        """Return one delivery record, or an empty mapping when the ID is unknown."""
        delivery_id = _validate_id(delivery_id, "delivery_id")
        values = self._delivery_by_id(delivery_id)
        return dict(values) if values is not None else {}

    @lru_cache(maxsize=8192)
    def _delivery_by_id(
        self, delivery_id: str
    ) -> Optional[Tuple[Tuple[str, object], ...]]:
        with self._connection("delivery_report.sqlite") as connection:
            row = connection.execute(
                "SELECT * FROM delivery_report WHERE delivery_id=?",
                (delivery_id,),
            ).fetchone()
        if row is None:
            return None
        _record_date(row["delivery_date"], "delivery_date", delivery_id)
        return tuple(dict(row).items())

    def video_segments(self, delivery_id: str, as_of: str) -> List[Dict[str, object]]:
        """Return latest cutoff-valid report for each distinct video segment."""
        delivery_id = _validate_id(delivery_id, "delivery_id")
        as_of = self._as_of(as_of)
        return _thaw_rows(self._video_segments(delivery_id, as_of))

    @lru_cache(maxsize=4096)
    def _video_segments(
        self, delivery_id: str, as_of: str
    ) -> Tuple[Tuple[Tuple[str, object], ...], ...]:
        with self._connection("video_segment_metrics.sqlite") as connection:
            rows = connection.execute(
                "SELECT * FROM video_segment_metrics "
                "WHERE delivery_id=? AND reported_on<=? "
                "ORDER BY segment_start_ms, segment_end_ms, reported_on DESC, "
                "segment_report_id DESC",
                (delivery_id, as_of),
            ).fetchall()
        latest: Dict[Tuple[object, object, object], sqlite3.Row] = {}
        for row in rows:
            report_id = str(row["segment_report_id"])
            _record_date(row["reported_on"], "reported_on", report_id)
            key = (row["delivery_id"], row["segment_start_ms"], row["segment_end_ms"])
            if key not in latest:
                latest[key] = row
        ordered = sorted(
            latest.values(),
            key=lambda row: (
                row["segment_start_ms"],
                row["segment_end_ms"],
                row["segment_report_id"],
            ),
        )
        return _freeze_rows(ordered)
