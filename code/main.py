"""Generate, validate, and evaluate campaign plans from the challenge dataset."""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from agent import CampaignAgent
from evaluator import Evaluator


ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"
OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]
JSON_FIELDS = (
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
)
METRIC_STATUSES = {
    "confirmed",
    "pending",
    "unavailable",
    "partial_window",
    "projected",
}


def compact_json(value: Any) -> str:
    """Serialize JSON compactly while preserving Decimal values as JSON numbers."""
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("JSON Decimal values must be finite")
        return format(value, "f")
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("JSON float values must be finite")
        return json.dumps(value, allow_nan=False)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ",".join(compact_json(item) for item in value) + "]"
    if isinstance(value, tuple):
        return "[" + ",".join(compact_json(item) for item in value) + "]"
    if isinstance(value, Mapping):
        parts = (
            compact_json(str(key)) + ":" + compact_json(item)
            for key, item in value.items()
        )
        return "{" + ",".join(parts) + "}"
    raise TypeError(f"Unsupported JSON value type: {type(value).__name__}")


def _decimal(value: Any, case_id: str, field: str) -> Decimal:
    """Parse a finite, non-negative monetary amount with a case-aware error."""
    if isinstance(value, bool) or value is None:
        raise ValueError(f"{case_id}: {field} must be a non-negative number")
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError(f"{case_id}: {field} must be a non-negative number") from None
    if not amount.is_finite() or amount < 0:
        raise ValueError(f"{case_id}: {field} must be finite and non-negative")
    return amount


def _require_text(value: Any, case_id: str, field: str) -> None:
    """Require a non-empty string and report the owning case and field."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{case_id}: {field} must be a non-empty string")


def _require_scope(value: Any, case_id: str, field: str) -> None:
    """Validate the scope object required by placement and metric records."""
    if not isinstance(value, dict):
        raise ValueError(f"{case_id}: {field} must be an object")
    _require_text(value.get("scope_id"), case_id, f"{field}.scope_id")


def _validate_metric(
    metric: Any,
    case_id: str,
    field: str,
    *,
    secondary: bool,
) -> None:
    """Validate the published primary or secondary metric object."""
    if not isinstance(metric, dict):
        raise ValueError(f"{case_id}: {field} must be an object")
    for key in ("name", "unit", "status"):
        _require_text(metric.get(key), case_id, f"{field}.{key}")
    if metric["status"] not in METRIC_STATUSES:
        raise ValueError(f"{case_id}: {field}.status is not a supported metric status")
    value = metric.get("value")
    if value is not None:
        if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
            raise ValueError(f"{case_id}: {field}.value must be numeric or null")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"{case_id}: {field}.value must be finite")
        if isinstance(value, Decimal) and not value.is_finite():
            raise ValueError(f"{case_id}: {field}.value must be finite")
    if secondary:
        if metric.get("operator") not in {"<=", ">=", "<", ">"}:
            raise ValueError(f"{case_id}: {field}.operator is invalid")
        limit = metric.get("limit")
        if limit is not None and (
            isinstance(limit, bool)
            or not isinstance(limit, (int, float, Decimal))
            or (isinstance(limit, float) and not math.isfinite(limit))
        ):
            raise ValueError(f"{case_id}: {field}.limit must be numeric or null")
        meets = metric.get("meets_limit")
        if meets is not None and not isinstance(meets, bool):
            raise ValueError(f"{case_id}: {field}.meets_limit must be boolean or null")


def _validate_plan_arrays(plan: Dict[str, Any], case_id: str) -> None:
    """Validate every output array and the nested objects defined by the contract."""
    for field in JSON_FIELDS:
        value = plan.get(field)
        if not isinstance(value, list):
            raise ValueError(f"{case_id}: {field} must be a JSON array")
        for index, item in enumerate(value):
            item_field = f"{field}[{index}]"
            if not isinstance(item, dict):
                raise ValueError(f"{case_id}: {item_field} must be an object")

    for index, allocation in enumerate(plan["allocations_json"]):
        field = f"allocations_json[{index}]"
        _require_text(allocation.get("ad_variant_id"), case_id, f"{field}.ad_variant_id")
        _require_scope(allocation.get("scope"), case_id, f"{field}.scope")
        allocation["allocation_usd"] = _decimal(
            allocation.get("allocation_usd"), case_id, f"{field}.allocation_usd"
        )

    for index, metrics in enumerate(plan["decision_metrics_json"]):
        field = f"decision_metrics_json[{index}]"
        _require_text(metrics.get("ad_variant_id"), case_id, f"{field}.ad_variant_id")
        _require_scope(metrics.get("scope"), case_id, f"{field}.scope")
        _validate_metric(metrics.get("primary"), case_id, f"{field}.primary", secondary=False)
        _validate_metric(metrics.get("secondary"), case_id, f"{field}.secondary", secondary=True)
        if "spend_usd" in metrics:
            metrics["spend_usd"] = _decimal(
                metrics["spend_usd"], case_id, f"{field}.spend_usd"
            )
        count = metrics.get("qualifying_outcomes")
        if count is not None and (
            isinstance(count, bool) or not isinstance(count, int) or count < 0
        ):
            raise ValueError(f"{case_id}: {field}.qualifying_outcomes must be a non-negative integer or null")

    for index, recommendation in enumerate(plan["creative_recommendations_json"]):
        field = f"creative_recommendations_json[{index}]"
        ad_id = recommendation.get("ad_variant_id")
        if ad_id is not None:
            _require_text(ad_id, case_id, f"{field}.ad_variant_id")
        for key in ("element", "proposed_change"):
            _require_text(recommendation.get(key), case_id, f"{field}.{key}")
        for key in ("reference", "reason", "source_id"):
            if key in recommendation and recommendation[key] is not None and not isinstance(recommendation[key], str):
                raise ValueError(f"{case_id}: {field}.{key} must be a string or null")

    for index, comparison in enumerate(plan["comparisons_json"]):
        field = f"comparisons_json[{index}]"
        status = comparison.get("status")
        if status not in {"analyzed", "proposed", "inconclusive", "invalid"}:
            raise ValueError(
                f"{case_id}: {field}.status must be analyzed, proposed, "
                "inconclusive, or invalid"
            )
        comparison_id = comparison.get("comparison_id")
        if comparison_id is not None:
            _require_text(comparison_id, case_id, f"{field}.comparison_id")
        for key in ("arms", "varied", "held_fixed"):
            values = comparison.get(key)
            if not isinstance(values, list) or not all(
                isinstance(value, str) and value.strip() for value in values
            ):
                raise ValueError(f"{case_id}: {field}.{key} must be an array of non-empty strings")
        finding_key = "decision_rule" if status == "proposed" else "finding"
        _require_text(comparison.get(finding_key), case_id, f"{field}.{finding_key}")

    for index, reference in enumerate(plan["evidence_refs_json"]):
        field = f"evidence_refs_json[{index}]"
        _require_text(reference.get("source_id"), case_id, f"{field}.source_id")
        _require_text(reference.get("detail"), case_id, f"{field}.detail")


def validate_plan(plan: Any, request: Mapping[str, Any]) -> Dict[str, Any]:
    """Validate and normalize one plan, including its exact budget reconciliation."""
    case_id = str(request.get("case_id", "<unknown>"))
    if not isinstance(plan, dict):
        raise ValueError(f"{case_id}: agent plan must be an object")

    required_fields = {"case_id", *JSON_FIELDS, "unallocated_budget_usd", "rationale"}
    missing = sorted(required_fields.difference(plan))
    if missing:
        raise ValueError(f"{case_id}: plan is missing required fields: {', '.join(missing)}")
    if plan["case_id"] != case_id:
        raise ValueError(f"{case_id}: plan.case_id does not match the request")
    _require_text(plan.get("rationale"), case_id, "rationale")
    _validate_plan_arrays(plan, case_id)

    budget = _decimal(request.get("budget_usd"), case_id, "request.budget_usd")
    unallocated = _decimal(
        plan.get("unallocated_budget_usd"), case_id, "unallocated_budget_usd"
    )
    allocated = sum(
        (row["allocation_usd"] for row in plan["allocations_json"]),
        start=Decimal("0"),
    )
    if allocated > budget:
        raise ValueError(
            f"{case_id}: allocations_json total {allocated} exceeds budget_usd {budget}"
        )
    expected_unallocated = budget - allocated
    if unallocated != expected_unallocated:
        raise ValueError(
            f"{case_id}: unallocated_budget_usd is {unallocated}; "
            f"expected {expected_unallocated} from budget {budget} minus allocations {allocated}"
        )
    plan["unallocated_budget_usd"] = unallocated
    return plan


def validate_template(template_path: Path) -> List[str]:
    """Load the output template header and require the exact challenge schema."""
    if not template_path.is_file():
        raise FileNotFoundError(f"Output template not found: {template_path}")
    with template_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
    if header != OUTPUT_COLUMNS:
        raise ValueError(
            f"Output template {template_path} has columns {header!r}; "
            f"expected {OUTPUT_COLUMNS!r}"
        )
    return list(header)


def validate_request_ids(requests: Sequence[Mapping[str, Any]]) -> None:
    """Reject missing or duplicate case IDs before starting expensive plan generation."""
    seen = set()
    duplicates = set()
    for index, request in enumerate(requests):
        case_id = request.get("case_id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError(f"Input request row {index + 2}: case_id is missing or empty")
        if case_id in seen:
            duplicates.add(case_id)
        seen.add(case_id)
    if duplicates:
        raise ValueError(
            "Input requests contain duplicate case_id values: "
            + ", ".join(sorted(duplicates))
        )


def _jsonable_plan(plan: Mapping[str, Any]) -> Dict[str, Any]:
    """Copy a plan with exact Decimal representations for currency fields."""
    normalized = dict(plan)
    normalized["allocations_json"] = [
        {**row, "allocation_usd": _decimal(
            row["allocation_usd"], str(plan["case_id"]), "allocation_usd"
        )}
        for row in plan["allocations_json"]
    ]
    return normalized


def save_output_atomic(
    output_path: Path,
    fieldnames: Sequence[str],
    requests: Sequence[Mapping[str, Any]],
    plans: Mapping[str, Mapping[str, Any]],
) -> None:
    """Write all validated plans to a same-directory temporary file, then replace."""
    temporary_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            suffix=".tmp",
            prefix=output_path.name + ".",
            dir=str(output_path.parent),
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            writer = csv.DictWriter(
                handle, fieldnames=fieldnames, lineterminator="\n"
            )
            writer.writeheader()
            for request in requests:
                case_id = str(request["case_id"])
                plan = plans[case_id]
                writer.writerow({
                    "case_id": plan["case_id"],
                    "allocations_json": compact_json(
                        _jsonable_plan(plan)["allocations_json"]
                    ),
                    "unallocated_budget_usd": format(
                        plan["unallocated_budget_usd"], "f"
                    ),
                    "decision_metrics_json": compact_json(
                        plan["decision_metrics_json"]
                    ),
                    "creative_recommendations_json": compact_json(
                        plan["creative_recommendations_json"]
                    ),
                    "comparisons_json": compact_json(plan["comparisons_json"]),
                    "evidence_refs_json": compact_json(plan["evidence_refs_json"]),
                    "rationale": plan["rationale"],
                })
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, output_path)
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def write_evaluation_report(path: Path, evaluation: Mapping[str, Any]) -> None:
    """Write verdicts using evaluator-provided findings and failures verbatim."""
    verdicts = evaluation.get("verdicts")
    if not isinstance(verdicts, list):
        raise ValueError("Evaluator result must contain a verdicts array")
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# Evaluation Report\n\n")
        handle.write(
            f"Scored cases: {len(verdicts)} | "
            f"Passed: {evaluation.get('passed', 0)} | "
            f"Failed: {evaluation.get('failed', 0)}\n\n"
        )
        for verdict in verdicts:
            case_id = verdict.get("case_id", "<missing>")
            handle.write(f"## {case_id}\n")
            handle.write(f"- Verdict: {verdict.get('verdict', 'unknown')}\n")
            handle.write(f"- Score: {verdict.get('score', 'not reported')}/100\n")
            findings = verdict.get("findings", [])
            failures = verdict.get("failures", [])
            if findings:
                handle.write("- Findings:\n")
                for finding in findings:
                    handle.write(f"  - {finding}\n")
            else:
                handle.write("- Findings: evaluator returned no findings.\n")
            if failures:
                handle.write("- Failures:\n")
                for failure in failures:
                    handle.write(f"  - {failure}\n")
            handle.write("\n")


def write_usage_report(
    path: Path,
    request_count: int,
    usage: Optional[Mapping[str, Any]] = None,
) -> None:
    """Report observed model usage, explicitly marking non-applicable zero usage."""
    report = dict(usage or {})
    calls = int(report.get("model_calls", 0))
    input_tokens = int(report.get("input_tokens", 0))
    output_tokens = int(report.get("output_tokens", 0))
    total_tokens = input_tokens + output_tokens
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write("# Token Usage and Cost Report\n\n")
        if calls == 0:
            handle.write("External model/API usage: not applicable; no API calls were made.\n\n")
        handle.write(f"- Provider: {report.get('provider') or 'none'}\n")
        handle.write(f"- Model: {report.get('model') or 'none'}\n")
        handle.write(f"- Model calls: {calls}\n")
        handle.write(f"- Input tokens: {input_tokens}\n")
        handle.write(f"- Output tokens: {output_tokens}\n")
        handle.write(f"- Total tokens: {total_tokens}\n")
        average = Decimal(total_tokens) / Decimal(request_count) if request_count else Decimal("0")
        handle.write(f"- Average tokens per request: {average:.2f}\n")
        raw_cost = report.get("estimated_cost_usd")
        if raw_cost is None:
            handle.write("- Estimated API cost: not available (no verified pricing configured)\n")
            handle.write("- Estimated API cost per request: not available\n")
        else:
            cost = Decimal(str(raw_cost))
            handle.write(f"- Estimated API cost: ${cost:.6f}\n")
            per_request = cost / Decimal(request_count) if request_count else Decimal("0")
            handle.write(f"- Estimated API cost per request: ${per_request:.6f}\n")
        if report.get("status"):
            handle.write(f"- API status: {report['status']}\n")


def _write_scored_traces(
    traces_dir: Path,
    requests: Sequence[Mapping[str, Any]],
    plans: Mapping[str, Mapping[str, Any]],
    verdicts: Mapping[str, Mapping[str, Any]],
) -> None:
    """Persist each request with its actual returned plan, evidence, and verdict."""
    traces_dir.mkdir(parents=True, exist_ok=True)
    for request in requests:
        case_id = str(request["case_id"])
        plan = plans[case_id]
        trace = {
            "request": dict(request),
            "decision_metadata": {
                "campaign_id": request.get("campaign_id"),
                "as_of": request.get("as_of"),
                "objective": request.get("objective"),
                "success_event": request.get("success_event"),
                "budget_usd": request.get("budget_usd"),
                "secondary_metric": request.get("secondary_metric"),
                "secondary_operator": request.get("secondary_operator"),
                "secondary_limit_pct": request.get("secondary_limit_pct"),
                "allocations": plan["allocations_json"],
                "decision_metrics": plan["decision_metrics_json"],
                "comparisons": plan["comparisons_json"],
            },
            "evidence_references": plan["evidence_refs_json"],
            "plan": plan,
            "evaluator": verdicts.get(case_id, {"verdict": "missing"}),
        }
        trace_path = traces_dir / f"{case_id}.json"
        with trace_path.open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(trace, handle, ensure_ascii=False, indent=2, default=str)


def _validate_evaluator_coverage(
    requests: Sequence[Mapping[str, Any]], evaluation: Mapping[str, Any]
) -> Dict[str, Dict[str, Any]]:
    """Require one evaluator verdict per input request without duplicate cases."""
    verdicts = evaluation.get("verdicts")
    if not isinstance(verdicts, list):
        raise ValueError("Evaluator result is missing the verdicts array")
    expected_ids = {str(request["case_id"]) for request in requests}
    actual_ids = [str(row.get("case_id")) for row in verdicts if isinstance(row, dict)]
    if len(actual_ids) != len(verdicts) or len(actual_ids) != len(set(actual_ids)):
        raise ValueError("Evaluator verdicts contain malformed or duplicate case IDs")
    if set(actual_ids) != expected_ids:
        missing = sorted(expected_ids - set(actual_ids))
        extra = sorted(set(actual_ids) - expected_ids)
        raise ValueError(f"Evaluator case coverage mismatch; missing={missing}, extra={extra}")
    return {str(row["case_id"]): row for row in verdicts}


def main() -> None:
    """Run all scored requests and write the output and evaluation artifacts."""
    request_path = DATASET / "marketing_requests.csv"
    template_path = DATASET / "output.csv"
    output_path = ROOT / "output.csv"
    if not request_path.is_file():
        raise FileNotFoundError(f"Marketing request CSV not found: {request_path}")
    fieldnames = validate_template(template_path)

    agent = CampaignAgent(str(ROOT))
    requests = agent.tools.load_requests(str(request_path))
    validate_request_ids(requests)
    if not requests:
        raise ValueError(f"No marketing requests found in {request_path}")

    plans: Dict[str, Dict[str, Any]] = {}
    total = len(requests)
    for index, request in enumerate(requests, start=1):
        case_id = str(request["case_id"])
        try:
            raw_plan = agent.plan(request)
            plan = validate_plan(raw_plan, request)
        except Exception as error:
            raise RuntimeError(f"Failed to generate valid plan for {case_id}: {error}") from error
        if case_id in plans:
            raise ValueError(f"{case_id}: generated more than one plan")
        plans[case_id] = plan
        if index == 1 or index % 25 == 0 or index == total:
            print(f"Processed {index}/{total} requests ({case_id})", flush=True)

    request_ids = {str(request["case_id"]) for request in requests}
    if set(plans) != request_ids or len(plans) != total:
        missing = sorted(request_ids - set(plans))
        extra = sorted(set(plans) - request_ids)
        raise ValueError(f"Plan coverage mismatch; missing={missing}, extra={extra}")

    evaluator = Evaluator(str(ROOT))
    evaluation = evaluator.evaluate_run(requests, plans)
    verdicts = _validate_evaluator_coverage(requests, evaluation)

    evaluation_dir = ROOT / "code" / "evaluation"
    traces_dir = evaluation_dir / "scored_traces"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    save_output_atomic(output_path, fieldnames, requests, plans)
    _write_scored_traces(traces_dir, requests, plans, verdicts)
    write_evaluation_report(evaluation_dir / "evaluation.md", evaluation)
    usage_report = getattr(agent, "usage_report", None)
    write_usage_report(
        evaluation_dir / "usage_report.md",
        len(requests),
        usage_report if isinstance(usage_report, Mapping) else None,
    )
    print(
        f"Wrote {len(plans)} plans to {output_path}; "
        f"{evaluation.get('passed', 0)} passed, "
        f"{evaluation.get('failed', 0)} failed evaluator checks.",
        flush=True,
    )


if __name__ == "__main__":
    main()
