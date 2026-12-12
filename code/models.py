from dataclasses import dataclass
from typing import Optional


@dataclass
class Candidate:
    ad_variant_id: str
    scope_id: str
    delivery_id: str
    historical_spend: float
    qualifying_outcomes: int
    primary_value: Optional[float]
    secondary_value: Optional[float]
    secondary_status: str
    secondary_meets_limit: Optional[bool]
    scope_cap: float
    ad_cap: float
