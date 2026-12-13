"""Typed values shared by the campaign-planning components."""

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Dict, List, Optional


@dataclass(frozen=True)
class RequestConstraints:
    """Validated request-side constraints, with source text for interpreted fields."""

    objective: str
    budget_usd: Decimal
    secondary_metric: str
    secondary_operator: str
    secondary_limit: Decimal
    minimum_confirmed_outcomes: Optional[int] = None
    requires_full_block: bool = False
    max_placements: Optional[int] = None
    project_block_outcomes: bool = False
    full_block_amount_usd: Optional[Decimal] = None
    full_block_evidence: Optional[str] = None
    requests_followup_test: bool = False
    unit_value_by_ad: Dict[str, Decimal] = field(default_factory=dict)
    interpretation_evidence: Dict[str, str] = field(default_factory=dict)


@dataclass
class Candidate:
    """An advertisement/scope performance aggregate using cutoff-valid evidence."""

    ad_variant_id: str
    scope_id: str
    delivery_ids: List[str]
    historical_spend: Decimal
    qualifying_outcomes: Optional[int]
    outcome_status: str
    outcome_report_ids: List[str]
    primary_value: Optional[Decimal]
    primary_status: str
    secondary_value: Optional[Decimal]
    secondary_numerator: Optional[int]
    secondary_denominator: Optional[int]
    secondary_status: str
    secondary_report_ids: List[str]
    secondary_meets_limit: Optional[bool]
    scope_cap: Optional[Decimal]
    ad_cap: Optional[Decimal]
    projected_outcomes: Optional[int] = None
    unit_value_source_id: Optional[str] = None
    impressions: int = 0
    clicks: int = 0
    observed_confirmed_outcomes: Optional[int] = None
    full_block_amount_usd: Optional[Decimal] = None
    full_block_source_id: Optional[str] = None
    full_block_issue: Optional[str] = None
    projected_net_value: Optional[Decimal] = None
    allocation_value: Optional[Decimal] = None
    allocation_value_status: str = "confirmed"
    projection_status: Optional[str] = None

    @property
    def delivery_id(self) -> str:
        """Return the sole delivery ID for compatibility with prior callers."""
        return self.delivery_ids[0] if self.delivery_ids else ""
