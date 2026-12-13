"""Conservative request validation and extraction of explicit buying constraints."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Dict, Mapping, Optional, Tuple

from models import RequestConstraints


SUPPORTED_OBJECTIVES = {
    "cost_per_outcome",
    "net_value",
    "max_confirmed_outcomes",
}
SUPPORTED_OPERATORS = {"<=", ">=", "<", ">"}
_MONEY = re.compile(r"(?P<symbol>\$)\s*(?P<amount>\d+(?:,\d{3})*(?:\.\d+)?)")
_AD_ID = re.compile(r"\b(?P<ad_id>ad_[A-Za-z0-9_-]+)\b", re.IGNORECASE)
_BLOCK_AMOUNT_PATTERNS = (
    re.compile(
        r"(?P<amount>\$\s*\d+(?:,\d{3})*(?:\.\d+)?)\s*"
        r"(?:(?:media|ad|booking)\s+)?(?:block|booking|reservation)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:block|booking|reservation)\b.{0,40}?\b(?:at|for)\s*"
        r"(?P<amount>\$\s*\d+(?:,\d{3})*(?:\.\d+)?)",
        re.IGNORECASE,
    ),
)


def _decimal(value: object, field: str, *, optional: bool = False) -> Optional[Decimal]:
    if value is None or (isinstance(value, str) and not value.strip()):
        if optional:
            return None
        raise ValueError(f"{field} is required")
    try:
        result = Decimal(str(value).replace(",", ""))
    except (InvalidOperation, ValueError):
        raise ValueError(f"{field} must be a valid decimal number") from None
    if not result.is_finite() or result < 0:
        raise ValueError(f"{field} must be finite and non-negative")
    return result


def _extract_unit_values(question: str) -> Tuple[Dict[str, Decimal], Dict[str, str]]:
    """Pair ad IDs with nearby dollar amounts only in contribution-price context."""
    unit_values: Dict[str, Decimal] = {}
    evidence: Dict[str, str] = {}
    for sentence in re.split(r"(?<=[.!?])\s+", question):
        if not re.search(r"\b(contribution|margin|value per|per qualifying)\b", sentence, re.I):
            continue
        ads = list(_AD_ID.finditer(sentence))
        amounts = list(_MONEY.finditer(sentence))
        available_ads = {match.group("ad_id"): match for match in ads}
        for amount_match in amounts:
            amount = Decimal(amount_match.group("amount").replace(",", ""))
            if not available_ads:
                continue
            ad_id, ad_match = min(
                available_ads.items(),
                key=lambda item: abs(item[1].start() - amount_match.start()),
            )
            unit_values[ad_id] = amount
            evidence[ad_id] = sentence.strip()
            del available_ads[ad_id]
    return unit_values, evidence


class RequestInterpreter:
    """Validate structured request fields and conservatively interpret explicit prose."""

    def __init__(self, llm_client: Optional[object] = None):
        self.llm_client = llm_client

    def interpret(
        self,
        request: Mapping[str, object],
        known_ad_ids: Optional[list[str]] = None,
    ) -> RequestConstraints:
        case_id = str(request.get("case_id", "<unknown>"))
        objective = request.get("objective")
        if objective not in SUPPORTED_OBJECTIVES:
            raise ValueError(
                f"{case_id}: unsupported objective {objective!r}; "
                f"expected one of {sorted(SUPPORTED_OBJECTIVES)}"
            )

        budget = _decimal(request.get("budget_usd"), f"{case_id}.budget_usd")
        secondary_metric = request.get("secondary_metric")
        if not isinstance(secondary_metric, str) or not secondary_metric.strip():
            raise ValueError(f"{case_id}: secondary_metric is missing")
        operator = request.get("secondary_operator")
        if operator not in SUPPORTED_OPERATORS:
            raise ValueError(f"{case_id}: unsupported secondary_operator {operator!r}")
        limit = _decimal(
            request.get("secondary_limit_pct"),
            f"{case_id}.secondary_limit_pct",
        )
        as_of = request.get("as_of")
        if not isinstance(as_of, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", as_of):
            raise ValueError(f"{case_id}: as_of must use YYYY-MM-DD format")
        for field in ("campaign_id", "success_event"):
            if not isinstance(request.get(field), str) or not str(request[field]).strip():
                raise ValueError(f"{case_id}: {field} is required")

        question = str(request.get("question") or "")
        minimum_match = re.search(
            r"\b(?:at least|minimum of)\s+(?P<count>\d+)\s+"
            r"(?:(?:confirmed|settled)\s+)?(?:qualifying\s+)?outcomes?\b",
            question,
            flags=re.IGNORECASE,
        )
        minimum = int(minimum_match.group("count")) if minimum_match else None
        block_matches = [
            match
            for pattern in _BLOCK_AMOUNT_PATTERNS
            for match in pattern.finditer(question)
        ]
        block_amounts = {
            Decimal(match.group("amount").replace("$", "").replace(",", "").strip())
            for match in block_matches
        }
        full_block_amount = (
            next(iter(block_amounts)) if len(block_amounts) == 1 else None
        )
        full_block_evidence = next(
            (
                match.group(0).strip()
                for match in block_matches
                if full_block_amount is not None
                and Decimal(
                    match.group("amount").replace("$", "").replace(",", "").strip()
                ) == full_block_amount
            ),
            None,
        )
        block_required = bool(re.search(
            r"\b(?:no\s+partial(?:\s+blocks?)?|complete\s+blocks?|"
            r"full[- ]budget\s+alternatives?)\b",
            question,
            flags=re.IGNORECASE,
        )) or full_block_amount is not None
        max_one = bool(re.search(
            r"\b(?:at\s+most\s+one|use\s+at\s+most\s+one|one\s+of\s+the\s+"
            r"(?:full[- ]budget\s+)?alternatives)\b",
            question,
            flags=re.IGNORECASE,
        ))
        max_placements = 1 if max_one else None
        project_block_outcomes = bool(re.search(
            r"\b(?:project|projected)\b.{0,150}\b(?:outcomes?|orders?|units?)\b"
            r".{0,180}\b(?:reservation|quoted|block|booking)\b"
            r"|\b(?:reservation|quoted|block|booking)\b.{0,180}"
            r"\b(?:project|projected)\b.{0,150}\b(?:outcomes?|orders?|units?)\b",
            question,
            flags=re.IGNORECASE,
        ))
        requests_followup_test = bool(re.search(
            r"\b(?:propose|recommend|design)\b.{0,80}\b(?:test|experiment)\b"
            r"|\bhow\s+would\s+you\s+test\b",
            question,
            flags=re.IGNORECASE,
        ))
        unit_values, unit_evidence = _extract_unit_values(question)

        outcome_value = _decimal(
            request.get("outcome_value_usd"),
            f"{case_id}.outcome_value_usd",
            optional=True,
        )
        if outcome_value is not None:
            unit_values["*"] = outcome_value
            unit_evidence["*"] = "outcome_value_usd structured request field"

        incentive = _decimal(
            request.get("incentive_cost_usd"),
            f"{case_id}.incentive_cost_usd",
            optional=True,
        )
        if incentive is not None:
            unit_values["__incentive__"] = incentive

        if (
            self.llm_client is not None
            and getattr(self.llm_client, "enabled", False)
            and objective == "net_value"
            and not unit_values
        ):
            interpreted = self.llm_client.interpret_constraints(
                question, known_ad_ids or []
            )
            for fact in interpreted:
                quote = fact.get("evidence_quote")
                if not isinstance(quote, str) or quote not in question:
                    continue
                kind = fact.get("kind")
                if kind == "unit_value":
                    ad_id = fact.get("ad_id")
                    if ad_id not in set(known_ad_ids or []):
                        continue
                    value = _decimal(fact.get("value"), f"{case_id}.unit_value")
                    if value is not None:
                        unit_values[ad_id] = value
                        unit_evidence[ad_id] = quote
                elif kind == "minimum_outcomes" and minimum is None:
                    try:
                        value = int(str(fact.get("value")))
                    except (TypeError, ValueError):
                        continue
                    if value >= 0 and str(value) in quote:
                        minimum = value
                elif kind == "full_block" and not block_required:
                    block_required = str(fact.get("value", "")).lower() in {
                        "true", "yes", "required"
                    }
                elif kind == "max_placements" and max_placements is None:
                    try:
                        value = int(str(fact.get("value")))
                    except (TypeError, ValueError):
                        continue
                    if value > 0 and str(value) in quote:
                        max_placements = value

        return RequestConstraints(
            objective=str(objective),
            budget_usd=budget,
            secondary_metric=secondary_metric.strip(),
            secondary_operator=str(operator),
            secondary_limit=limit,
            minimum_confirmed_outcomes=minimum,
            requires_full_block=block_required,
            max_placements=max_placements,
            project_block_outcomes=project_block_outcomes,
            full_block_amount_usd=full_block_amount,
            full_block_evidence=full_block_evidence,
            requests_followup_test=requests_followup_test,
            unit_value_by_ad=unit_values,
            interpretation_evidence=unit_evidence,
        )
