from typing import Literal

from pydantic import BaseModel, Field


class CallTurn(BaseModel):
    call_id: str = Field(min_length=1, max_length=128)
    turn_number: int = Field(ge=1)
    speaker: Literal["agent", "user"]
    text: str = Field(min_length=1, max_length=4000)
    timestamp_ms: int = Field(ge=0)
    ground_truth: dict = Field(
        default_factory=lambda: {
            "loan_emi": 0.0,
            "interest_rate": 0.0,
            "kyc_verified": False,
        },
        max_length=32,
    )


class AuditResult(BaseModel):
    call_id: str
    turn_number: int = Field(ge=1)
    status: Literal["PASS", "FLAG", "BLOCK"]
    violated_rules: list[str] = Field(default_factory=list)
    risk_score: float = Field(ge=0.0, le=1.0)
    latency_ms: float = Field(ge=0.0)
