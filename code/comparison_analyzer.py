"""Statistical analysis for completed, cutoff-valid experiment assignments."""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from scipy.stats import fisher_exact
from statsmodels.stats.proportion import proportion_confint

from models import RequestConstraints
from tools import DataTools


MIN_CLICKS_PER_ARM = 30


def _rate_ci(count: int, nobs: int) -> Tuple[float, float]:
    lower, upper = proportion_confint(count, nobs, alpha=0.05, method="wilson")
    return float(lower), float(upper)


def _difference_ci(
    first_count: int,
    first_n: int,
    second_count: int,
    second_n: int,
) -> Tuple[float, float]:
    difference = second_count / second_n - first_count / first_n
    first_low, first_high = _rate_ci(first_count, first_n)
    second_low, second_high = _rate_ci(second_count, second_n)
    lower = difference - (
        (second_count / second_n - second_low) ** 2
        + (first_high - first_count / first_n) ** 2
    ) ** 0.5
    upper = difference + (
        (second_high - second_count / second_n) ** 2
        + (first_count / first_n - first_low) ** 2
    ) ** 0.5
    return lower, upper


def _arm_metrics(
    delivery_ids: Sequence[str],
    event: str,
    secondary_metric: str,
    as_of: str,
    tools: DataTools,
) -> Dict[str, Any]:
    outcomes = 0
    clicks = impressions = 0
    spend = Decimal("0")
    outcome_ids: List[str] = []
    secondary_ids: List[str] = []
    secondary_statuses: List[str] = []
    secondary_num = secondary_den = 0
    outcome_statuses: List[str] = []
    for delivery_id in delivery_ids:
        delivery = tools.delivery_by_id(delivery_id)
        if not delivery or str(delivery["delivery_date"]) > as_of:
            return {"status": "invalid", "reason": f"{delivery_id} has no eligible delivery record by cutoff"}
        outcome = tools.outcome_for_delivery(delivery_id, event, as_of)
        outcome_statuses.append(outcome["status"])
        if outcome.get("report_id"):
            outcome_ids.append(outcome["report_id"])
        if outcome["status"] == "confirmed" and outcome["count"] is not None:
            outcomes += int(outcome["count"])
        clicks += int(delivery.get("clicks") or 0)
        impressions += int(delivery.get("impressions") or 0)
        spend += Decimal(str(delivery.get("spend_usd") or 0))

        secondary = tools.secondary_for_delivery(
            delivery_id, secondary_metric, as_of
        )
        secondary_statuses.append(secondary["status"])
        if secondary.get("report_id"):
            secondary_ids.append(secondary["report_id"])
        if secondary["status"] == "confirmed":
            secondary_num += int(secondary["numerator"])
            secondary_den += int(secondary["denominator"])

    outcome_status = (
        "confirmed" if outcome_statuses and all(s == "confirmed" for s in outcome_statuses)
        else "partial_window" if "confirmed" in outcome_statuses
        else "pending" if "pending" in outcome_statuses
        else "unavailable"
    )
    secondary_status = (
        "confirmed" if secondary_statuses and all(s == "confirmed" for s in secondary_statuses)
        else "partial_window" if "confirmed" in secondary_statuses
        else "pending" if "pending" in secondary_statuses
        else "unavailable"
    )
    if outcome_status != "confirmed":
        return {
            "status": outcome_status,
            "outcome_status": outcome_status,
            "secondary_status": secondary_status,
            "report_ids": outcome_ids + secondary_ids,
            "reason": "one or more arm outcome reports are not confirmed by the cutoff",
        }
    if clicks <= 0 or outcomes > clicks:
        return {
            "status": "invalid",
            "reason": "qualifying outcomes cannot be compared against the observed click denominator",
            "outcomes": outcomes,
            "clicks": clicks,
            "report_ids": outcome_ids + secondary_ids,
        }

    secondary_rate = (
        Decimal(100) * Decimal(secondary_num) / Decimal(secondary_den)
        if secondary_status == "confirmed" and secondary_den > 0 else None
    )
    return {
        "status": "ready",
        "outcome_status": outcome_status,
        "secondary_status": secondary_status,
        "qualifying_outcomes": outcomes,
        "clicks": clicks,
        "impressions": impressions,
        "spend_usd": spend,
        "cost_per_outcome_usd": (
            spend / Decimal(outcomes) if outcomes > 0 else None
        ),
        "outcome_rate": outcomes / clicks,
        "outcome_report_ids": outcome_ids,
        "secondary_report_ids": secondary_ids,
        "secondary_numerator": secondary_num if secondary_status == "confirmed" else None,
        "secondary_denominator": secondary_den if secondary_status == "confirmed" else None,
        "secondary_rate_pct": secondary_rate,
        "report_ids": outcome_ids + secondary_ids,
    }


def analyze_comparisons(
    request: Mapping[str, Any],
    constraints: RequestConstraints,
    delivery_ids: Iterable[str],
    tools: DataTools,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Analyze experiments linked to current candidate deliveries, without assuming winners."""
    linked = tuple(sorted(set(delivery_ids)))
    metadata = tools.comparisons(linked, str(request["as_of"]))
    comparison_ids = sorted({row["comparison_id"] for row in metadata})
    all_arms = tools.comparison_arms(comparison_ids, str(request["as_of"]))
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for row in all_arms:
        grouped.setdefault(row["comparison_id"], []).append(row)

    results: List[Dict[str, Any]] = []
    all_report_ids: List[str] = []
    for comparison_id, rows in sorted(grouped.items()):
        by_arm: Dict[str, List[Dict[str, Any]]] = {}
        for row in rows:
            by_arm.setdefault(row["arm_id"], []).append(row)
        if len(by_arm) < 2:
            results.append({
                "status": "invalid",
                "comparison_id": comparison_id,
                "arms": sorted(by_arm),
                "varied": sorted({r["changed_element"] for r in rows if r.get("changed_element")}),
                "held_fixed": sorted({r["held_fixed"] for r in rows if r.get("held_fixed")}),
                "finding": "Invalid comparison: fewer than two assigned arms are available by the cutoff.",
            })
            continue

        arm_details: List[Dict[str, Any]] = []
        statuses: List[str] = []
        source_reports: List[str] = []
        for arm_id, assignments in sorted(by_arm.items()):
            ids = sorted({str(row["delivery_id"]) for row in assignments})
            stats = _arm_metrics(
                ids,
                str(request["success_event"]),
                constraints.secondary_metric,
                str(request["as_of"]),
                tools,
            )
            statuses.append(str(stats.get("status", "invalid")))
            source_reports.extend(stats.get("report_ids", []))
            arm_detail: Dict[str, Any] = {
                "arm_id": arm_id,
                "delivery_ids": ids,
                "status": stats.get("status"),
                "outcome_status": stats.get("outcome_status"),
                "secondary_status": stats.get("secondary_status"),
                "qualifying_outcomes": stats.get("qualifying_outcomes"),
                "clicks": stats.get("clicks"),
                "impressions": stats.get("impressions"),
                "spend_usd": stats.get("spend_usd"),
                "cost_per_outcome_usd": stats.get("cost_per_outcome_usd"),
                "outcome_rate": stats.get("outcome_rate"),
                "secondary_numerator": stats.get("secondary_numerator"),
                "secondary_denominator": stats.get("secondary_denominator"),
                "secondary_rate_pct": stats.get("secondary_rate_pct"),
                "secondary_meets_limit": (
                    None if stats.get("secondary_rate_pct") is None
                    else (
                        stats["secondary_rate_pct"] <= constraints.secondary_limit
                        if constraints.secondary_operator == "<="
                        else stats["secondary_rate_pct"] >= constraints.secondary_limit
                        if constraints.secondary_operator == ">="
                        else stats["secondary_rate_pct"] < constraints.secondary_limit
                        if constraints.secondary_operator == "<"
                        else stats["secondary_rate_pct"] > constraints.secondary_limit
                    )
                ),
                "report_ids": stats.get("report_ids", []),
            }
            if stats.get("reason"):
                arm_detail["reason"] = stats["reason"]
            if stats.get("status") == "ready":
                rate = float(stats["outcome_rate"])
                low, high = _rate_ci(int(stats["qualifying_outcomes"]), int(stats["clicks"]))
                arm_detail["outcome_rate_ci_95"] = [low, high]
            arm_details.append(arm_detail)

        common = {
            "comparison_id": comparison_id,
            "arms": [row["arm_id"] for row in arm_details],
            "varied": sorted({r["changed_element"] for r in rows if r.get("changed_element")}),
            "held_fixed": sorted({r["held_fixed"] for r in rows if r.get("held_fixed")}),
            "arm_results": arm_details,
        }
        all_report_ids.extend(source_reports)
        if "invalid" in statuses:
            results.append({
                **common,
                "status": "invalid",
                "finding": "Invalid comparison: an arm lacks a cutoff-valid delivery or has incompatible outcome counts.",
            })
            continue
        if any(status != "ready" for status in statuses):
            results.append({
                **common,
                "status": "inconclusive",
                "finding": "Inconclusive: one or more arm outcomes remain pending, partial, or unavailable by the cutoff.",
            })
            continue

        min_clicks = min(int(arm["clicks"] or 0) for arm in arm_details)
        if min_clicks < MIN_CLICKS_PER_ARM:
            results.append({
                **common,
                "status": "inconclusive",
                "sample_adequacy": {
                    "adequate": False,
                    "minimum_clicks_per_arm": MIN_CLICKS_PER_ARM,
                    "observed_minimum_clicks": min_clicks,
                },
                "finding": (
                    f"Inconclusive: the smallest arm has {min_clicks} clicks; "
                    f"at least {MIN_CLICKS_PER_ARM} per arm are required for this comparison."
                ),
            })
            continue

        if len(arm_details) != 2:
            results.append({
                **common,
                "status": "inconclusive",
                "finding": "Inconclusive: the available test has more than two arms; pairwise analysis is not enabled.",
            })
            continue

        first, second = arm_details
        counts = [int(first["qualifying_outcomes"]), int(second["qualifying_outcomes"])]
        nobs = [int(first["clicks"]), int(second["clicks"])]
        test = fisher_exact(
            [
                [counts[1], nobs[1] - counts[1]],
                [counts[0], nobs[0] - counts[0]],
            ],
            alternative="two-sided",
        )
        p_value = float(test.pvalue)
        diff_low, diff_high = _difference_ci(counts[0], nobs[0], counts[1], nobs[1])
        difference = second["outcome_rate"] - first["outcome_rate"]
        significant = (
            p_value < 0.05 and (diff_low > 0 or diff_high < 0)
        )
        results.append({
            **common,
            "status": "analyzed",
            "sample_adequacy": {
                "adequate": True,
                "minimum_clicks_per_arm": MIN_CLICKS_PER_ARM,
                "observed_minimum_clicks": min_clicks,
            },
            "absolute_lift": difference,
            "absolute_lift_ci_95": [diff_low, diff_high],
            "relative_lift": (
                difference / first["outcome_rate"]
                if first["outcome_rate"] else None
            ),
            "p_value_two_sided": float(p_value),
            "statistically_significant_at_0_05": significant,
            "significance_test": "two-sided Fisher exact test",
            "difference_interval": "95% Newcombe-Wilson interval",
            "finding": (
                f"Outcome rate per click was {first['outcome_rate']:.4f} for "
                f"{first['arm_id']} and {second['outcome_rate']:.4f} for "
                f"{second['arm_id']}; absolute lift (second minus first) "
                f"{difference:.4f}, 95% CI [{diff_low:.4f}, {diff_high:.4f}], "
                f"two-sided p={float(p_value):.4g}. "
                + (
                    "The difference is statistically significant; interpret it alongside cost and the secondary limit."
                    if significant
                    else "The data do not establish a statistically significant difference; the exact test and difference interval are both considered."
                )
            ),
        })
    return results, sorted(set(all_report_ids))
