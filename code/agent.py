"""Campaign planning facade: retrieve evidence, calculate, constrain, and explain."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from budget_optimizer import allocate_budget
from comparison_analyzer import analyze_comparisons
from llm_client import LLMClient
from media_analyzer import MediaAnalyzer
from metrics import aggregate_candidates
from models import Candidate, RequestConstraints
from request_interpreter import RequestInterpreter
from tools import DataTools


def _rounded(value: Optional[Decimal], places: str = "0.01") -> Optional[Decimal]:
    return value.quantize(Decimal(places)) if value is not None else None


def _timecode(milliseconds: int) -> str:
    seconds = max(0, int(milliseconds)) // 1000
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


class CampaignAgent:
    """Public campaign agent facade. `plan(request)` returns one output-contract row."""

    def __init__(self, root: str):
        self.root = Path(root).resolve()
        self.tools = DataTools(str(self.root))
        self.llm_client = LLMClient()
        self.interpreter = RequestInterpreter(self.llm_client)
        self.media_analyzer = MediaAnalyzer(
            str(self.root / "dataset"),
            self.llm_client if self.llm_client.vision_enabled else None,
        )
        self._constraints: Dict[str, RequestConstraints] = {}

    @property
    def usage_report(self) -> Dict[str, Any]:
        """Return observed API usage for the current agent instance."""
        return self.llm_client.usage_report

    def _interpret(self, request: Mapping[str, Any]) -> RequestConstraints:
        campaign_ads = self.tools.campaign_ads(str(request.get("campaign_id", "")))
        constraints = self.interpreter.interpret(
            request,
            known_ad_ids=[str(ad["ad_id"]) for ad in campaign_ads],
        )
        self._constraints[str(request["case_id"])] = constraints
        return constraints

    def candidates(
        self, request: Dict[str, Any]
    ) -> Tuple[List[Candidate], List[Dict[str, Any]]]:
        """Return aggregated ad/scope candidates and their underlying evidence rows."""
        constraints = self._constraints.get(str(request.get("case_id")))
        if constraints is None:
            constraints = self._interpret(request)
        return aggregate_candidates(request, constraints, self.tools)

    def _candidate_sort_key(
        self, request: Mapping[str, Any], candidate: Candidate
    ) -> Tuple[int, Decimal]:
        """Expose the objective-aware ordering used by the budget optimizer."""
        value = candidate.allocation_value
        if value is None and request["objective"] == "max_confirmed_outcomes":
            value = (
                Decimal(candidate.qualifying_outcomes)
                if candidate.qualifying_outcomes is not None else None
            )
        if value is None:
            value = candidate.primary_value
        if value is None:
            return (1, Decimal("0"))
        objective = str(request["objective"])
        if objective == "cost_per_outcome":
            return (0, value)
        if objective in {"net_value", "max_confirmed_outcomes"}:
            return (0, -value)
        raise ValueError(f"{request.get('case_id')}: unsupported objective {objective!r}")

    def allocate(
        self, request: Dict[str, Any], candidates: List[Candidate]
    ) -> List[Dict[str, Any]]:
        """Allocate budget through the deterministic hard-constraint optimizer."""
        constraints = self._constraints.get(str(request.get("case_id")))
        if constraints is None:
            constraints = self._interpret(request)
        allocations, _ = allocate_budget(constraints, candidates)
        return allocations

    def _metrics_output(
        self, candidate: Candidate, constraints: RequestConstraints
    ) -> Dict[str, Any]:
        """Build the published primary/secondary metric records for one placement."""
        if constraints.objective == "cost_per_outcome":
            primary_name, primary_unit = "cost_per_outcome", "USD"
        elif constraints.objective == "max_confirmed_outcomes":
            primary_name = "max_confirmed_outcomes"
            primary_unit = "count"
        else:
            primary_name, primary_unit = "net_value", "USD"

        result = {
            "ad_variant_id": candidate.ad_variant_id,
            "scope": {"scope_id": candidate.scope_id},
            "spend_usd": _rounded(candidate.historical_spend),
            "qualifying_outcomes": candidate.qualifying_outcomes,
            "delivery_ids": candidate.delivery_ids,
            "primary": {
                "name": primary_name,
                "value": _rounded(candidate.primary_value),
                "unit": primary_unit,
                "status": candidate.primary_status,
            },
            "secondary": {
                "name": constraints.secondary_metric,
                "value": _rounded(candidate.secondary_value),
                "unit": "percent",
                "status": candidate.secondary_status,
                "operator": constraints.secondary_operator,
                "limit": constraints.secondary_limit,
                "meets_limit": candidate.secondary_meets_limit,
                "numerator": candidate.secondary_numerator,
                "denominator": candidate.secondary_denominator,
            },
        }
        if candidate.observed_confirmed_outcomes is not None and (
            candidate.outcome_status != "confirmed"
        ):
            result["observed_confirmed_outcomes"] = (
                candidate.observed_confirmed_outcomes
            )
        if candidate.projection_status is not None:
            projection = {
                "status": candidate.projection_status,
                "block_amount_usd": _rounded(candidate.full_block_amount_usd),
                "source_id": candidate.full_block_source_id,
            }
            if candidate.projected_outcomes is not None:
                projection["projected_outcomes"] = candidate.projected_outcomes
            if candidate.projected_net_value is not None:
                projection["projected_net_value_usd"] = _rounded(
                    candidate.projected_net_value
                )
            if candidate.full_block_issue:
                projection["reason"] = candidate.full_block_issue
            result["projection"] = projection
        return result

    def _creative_recommendations(
        self,
        request: Mapping[str, Any],
        constraints: RequestConstraints,
        allocations: List[Dict[str, Any]],
        candidates: List[Candidate],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[Dict[str, str]]]:
        """Ground any requested test idea in actual ad copy, media, or segment metrics."""
        recommendations: List[Dict[str, Any]] = []
        media_trace: Dict[str, Any] = {}
        evidence_refs: List[Dict[str, str]] = []
        if not constraints.requests_followup_test:
            return recommendations, media_trace, evidence_refs

        candidate_by_key = {
            (candidate.ad_variant_id, candidate.scope_id): candidate
            for candidate in candidates
        }
        for allocation in allocations[:1]:
            ad_id = allocation["ad_variant_id"]
            scope_id = allocation["scope"]["scope_id"]
            candidate = candidate_by_key[(ad_id, scope_id)]
            ad = self.tools.ad_info(ad_id)
            media = self.media_analyzer.analyze_ad(ad) if ad else {
                "status": "missing_ad_record",
                "semantic_analysis": "not_run",
            }
            media_trace[ad_id] = media
            segments = []
            for delivery_id in candidate.delivery_ids:
                segments.extend(
                    self.tools.video_segments(delivery_id, str(request["as_of"]))
                )
            strongest_segment = max(
                segments,
                key=lambda row: (
                    int(row.get("cta_clicks") or 0),
                    int(row.get("playbacks_at_end") or 0),
                ),
                default=None,
            )
            if strongest_segment is not None:
                start = _timecode(int(strongest_segment["segment_start_ms"]))
                end = _timecode(int(strongest_segment["segment_end_ms"]))
                reference = f"{start}–{end}"
                cta_clicks = int(strongest_segment.get("cta_clicks") or 0)
                recommendations.append({
                    "ad_variant_id": ad_id,
                    "element": "video opening",
                    "proposed_change": (
                        f"Test opening with the existing video segment at {reference}; "
                        f"it recorded {cta_clicks} CTA clicks in the supplied segment report. "
                        "Keep audience, placement, offer, copy, and CTA fixed."
                    ),
                    "reference": reference,
                    "reason": (
                        "The recommendation uses observed segment engagement; "
                        "local metadata inspection does not establish semantic scene content."
                    ),
                    "source_id": strongest_segment["segment_report_id"],
                })
                evidence_refs.append({
                    "source_id": strongest_segment["segment_report_id"],
                    "detail": (
                        f"Video segment {reference} has {cta_clicks} CTA clicks; "
                        "supports a controlled opening-position test, not a claim about scene meaning."
                    ),
                })
            elif ad:
                copy = str(ad.get("ad_copy") or "").strip()
                cta = str(ad.get("cta") or "").strip()
                if copy or cta:
                    references = []
                    if copy:
                        references.append(f"current copy: {copy}")
                    if cta:
                        references.append(f"current CTA: {cta}")
                    recommendations.append({
                        "ad_variant_id": ad_id,
                        "element": "ad copy or CTA",
                        "proposed_change": (
                            "Use the supplied copy and CTA as the control; test one "
                            "single message or CTA change and keep the other fixed."
                        ),
                        "reference": "; ".join(references),
                        "reason": (
                            "These are the actual catalog fields for the funded variant. "
                            "No semantic image/video interpretation was used."
                        ),
                        "source_id": ad_id,
                    })
                    evidence_refs.append({
                        "source_id": ad_id,
                        "detail": "Ad catalog copy and CTA are the verified creative control for a one-variable test.",
                    })
                else:
                    recommendations.append({
                        "ad_variant_id": ad_id,
                        "element": "creative asset",
                        "proposed_change": (
                            "Keep the current asset as the control and test one "
                            "client-approved visual change; no semantic visual claim is made."
                        ),
                        "reference": media.get("media_path"),
                        "reason": (
                            f"Local media inspection status: {media.get('status')}; "
                            f"semantic analysis: {media.get('semantic_analysis', 'not_run')}."
                        ),
                        "source_id": ad_id,
                    })
                    evidence_refs.append({
                        "source_id": ad_id,
                        "detail": "Ad catalog identifies the creative asset; local inspection did not establish its semantic content.",
                    })
        return recommendations, media_trace, evidence_refs

    def _evidence(
        self,
        request: Mapping[str, Any],
        constraints: RequestConstraints,
        candidates: List[Candidate],
        raw_evidence: List[Dict[str, Any]],
        comparison_results: List[Dict[str, Any]],
        comparison_report_ids: List[str],
        creative_refs: List[Dict[str, str]],
    ) -> List[Dict[str, str]]:
        """Deduplicate source citations and tie each to the claim it can support."""
        result: Dict[str, str] = {
            str(request["case_id"]): (
                f"Request objective={constraints.objective}; budget={constraints.budget_usd}; "
                f"cutoff={request['as_of']}; secondary constraint="
                f"{constraints.secondary_metric} {constraints.secondary_operator} "
                f"{constraints.secondary_limit}."
            )
        }
        for ad_id, quote in constraints.interpretation_evidence.items():
            result[str(request["case_id"])] += (
                f" Interpreted signed unit value for {ad_id} from request text: "
                f"{quote}"
            )
        if constraints.full_block_amount_usd is not None:
            result[str(request["case_id"])] += (
                f" Interpreted full-block amount "
                f"${constraints.full_block_amount_usd} from request text: "
                f"{constraints.full_block_evidence or 'explicit block amount'}."
            )
        for candidate in candidates:
            ad_id, scope_id = candidate.ad_variant_id, candidate.scope_id
            for delivery_id in candidate.delivery_ids:
                delivery = self.tools.delivery_by_id(delivery_id)
                result[delivery_id] = (
                    f"{ad_id} delivered in {scope_id} on {delivery.get('delivery_date')}; "
                    f"spend={delivery.get('spend_usd')} USD, clicks={delivery.get('clicks')}, "
                    f"impressions={delivery.get('impressions')}."
                )
            for report_id in candidate.outcome_report_ids:
                result[report_id] = (
                    f"Latest outcome record for {ad_id} in {scope_id} as of "
                    f"{request['as_of']}; aggregate qualifying outcomes="
                    f"{candidate.qualifying_outcomes}, status={candidate.outcome_status}."
                )
            for report_id in candidate.secondary_report_ids:
                result[report_id] = (
                    f"Latest {constraints.secondary_metric} record for {ad_id} in "
                    f"{scope_id}; counts={candidate.secondary_numerator}/"
                    f"{candidate.secondary_denominator}, status={candidate.secondary_status}."
                )
            for limit in self.tools.ad_limit_records(
                scope_id, ad_id, str(request["as_of"])
            ):
                result[limit["limit_id"]] = (
                    f"Effective ad/scope cap for {ad_id} in {scope_id}: "
                    f"{limit['max_spend_usd']} USD; {limit['reason']}"
                )
            if candidate.unit_value_source_id:
                for limit in self.tools.ad_limit_records(
                    scope_id, ad_id, str(request["as_of"])
                ):
                    if limit["limit_id"] == candidate.unit_value_source_id:
                        result[limit["limit_id"]] = (
                            f"Signed contribution term for {ad_id}: {limit['reason']}"
                        )
            result[ad_id] = (
                f"Creative catalog record for {ad_id}: ad copy and CTA; "
                f"asset={self.tools.ad_info(ad_id).get('media_path') or 'not attached'}."
            )
        for comparison in comparison_results:
            comparison_id = comparison.get("comparison_id")
            if comparison_id:
                result[str(comparison_id)] = (
                    f"Completed comparison assignments and analysis status "
                    f"{comparison.get('status')} as of {request['as_of']}."
                )
        for row in comparison_report_ids:
            result.setdefault(
                row,
                f"Outcome or secondary report used in the cutoff-aware comparison analysis.",
            )
        for reference in creative_refs:
            result[reference["source_id"]] = reference["detail"]
        return [
            {"source_id": source_id, "detail": detail}
            for source_id, detail in sorted(result.items())
        ]

    def _rationale(
        self,
        request: Mapping[str, Any],
        constraints: RequestConstraints,
        allocations: List[Dict[str, Any]],
        reasons: Mapping[str, str],
    ) -> str:
        """Summarize actual funding and rejection causes without inventing evidence."""
        allocated = sum(
            (Decimal(str(row["allocation_usd"])) for row in allocations),
            start=Decimal("0"),
        )
        remaining = constraints.budget_usd - allocated
        if allocations:
            funded = ", ".join(
                f"{row['ad_variant_id']} in {row['scope']['scope_id']} "
                f"for ${row['allocation_usd']}"
                for row in allocations
            )
            explanation = f"Funded {funded}."
        else:
            explanation = "No placement met the evidence and constraint requirements for funding."
        common_reasons = list(dict.fromkeys(reasons.values()))
        if common_reasons:
            explanation += " Candidate review: " + "; ".join(common_reasons[:4]) + "."
        return (
            f"{explanation} The plan optimizes {constraints.objective} for "
            f"{request['success_event']}, applies the {constraints.secondary_metric} "
            f"{constraints.secondary_operator} {constraints.secondary_limit}% constraint, "
            f"allocates ${allocated}, and leaves ${remaining} unallocated."
        )

    def plan(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Create a cutoff-aware plan with evidence, computed metrics, and test analysis."""
        constraints = self._interpret(request)
        candidates, raw_evidence = aggregate_candidates(
            request, constraints, self.tools
        )
        allocations, candidate_reasons = allocate_budget(constraints, candidates)
        linked_deliveries = [
            delivery_id
            for candidate in candidates
            for delivery_id in candidate.delivery_ids
        ]
        comparisons, comparison_report_ids = analyze_comparisons(
            request, constraints, linked_deliveries, self.tools
        )

        if constraints.requests_followup_test and allocations:
            recommendations, media_trace, creative_refs = self._creative_recommendations(
                request, constraints, allocations, candidates
            )
            selected = allocations[0]
            ad_id = selected["ad_variant_id"]
            selected_scope = selected["scope"]["scope_id"]
            if not any(item.get("status") == "proposed" for item in comparisons):
                comparisons.append({
                    "status": "proposed",
                    "comparison_id": None,
                    "arms": ["current funded creative", "one controlled creative edit"],
                    "varied": [
                        recommendations[0]["element"]
                        if recommendations else "one client-specified creative element"
                    ],
                    "held_fixed": [
                        "audience",
                        "placement",
                        "offer",
                        "copy",
                        "CTA",
                        "spend",
                    ],
                    "decision_rule": (
                        f"Adopt the edit only if it improves {request['success_event']} "
                        f"and {constraints.secondary_metric} meets "
                        f"{constraints.secondary_operator} {constraints.secondary_limit}% "
                        "after both arms settle."
                    ),
                })
        else:
            recommendations, media_trace, creative_refs = [], {}, []

        decision_metrics = [
            self._metrics_output(candidate, constraints)
            for candidate in candidates
        ]
        evidence_refs = self._evidence(
            request,
            constraints,
            candidates,
            raw_evidence,
            comparisons,
            comparison_report_ids,
            creative_refs,
        )
        rationale = self._rationale(
            request, constraints, allocations, candidate_reasons
        )
        allocated = sum(
            (Decimal(str(row["allocation_usd"])) for row in allocations),
            start=Decimal("0"),
        )
        plan = {
            "case_id": str(request["case_id"]),
            "allocations_json": allocations,
            "unallocated_budget_usd": constraints.budget_usd - allocated,
            "decision_metrics_json": decision_metrics,
            "creative_recommendations_json": recommendations,
            "comparisons_json": comparisons,
            "evidence_refs_json": evidence_refs,
            "rationale": rationale,
            "_trace": {
                "interpretation": {
                    "minimum_confirmed_outcomes": constraints.minimum_confirmed_outcomes,
                    "requires_full_block": constraints.requires_full_block,
                    "max_placements": constraints.max_placements,
                    "project_block_outcomes": constraints.project_block_outcomes,
                    "full_block_amount_usd": constraints.full_block_amount_usd,
                    "full_block_evidence": constraints.full_block_evidence,
                    "unit_value_by_ad": constraints.unit_value_by_ad,
                    "interpretation_evidence": constraints.interpretation_evidence,
                },
                "candidate_reasons": candidate_reasons,
                "candidate_delivery_ids": {
                    f"{candidate.ad_variant_id}@{candidate.scope_id}": candidate.delivery_ids
                    for candidate in candidates
                },
                "candidate_metrics": {
                    f"{candidate.ad_variant_id}@{candidate.scope_id}": {
                        "primary_value": candidate.primary_value,
                        "primary_status": candidate.primary_status,
                        "allocation_value": candidate.allocation_value,
                        "allocation_value_status": candidate.allocation_value_status,
                        "full_block_amount_usd": candidate.full_block_amount_usd,
                        "full_block_source_id": candidate.full_block_source_id,
                        "full_block_issue": candidate.full_block_issue,
                        "projected_outcomes": candidate.projected_outcomes,
                        "projected_net_value": candidate.projected_net_value,
                    }
                    for candidate in candidates
                },
                "media_analysis": media_trace,
                "llm_usage": self.usage_report,
            },
        }
        return plan
