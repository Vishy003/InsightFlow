from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field, field_validator


class CustomerRecord(BaseModel):
    record_id: str = Field(min_length=1, max_length=64)
    age: int = Field(ge=18, le=100)
    monthly_spend: float = Field(ge=0, le=100000)
    support_tickets: int = Field(ge=0, le=100)
    account_tenure_months: int = Field(ge=1, le=1200)
    region: str = Field(min_length=1, max_length=64)
    device_type: str = Field(min_length=1, max_length=64)
    is_active: bool

    @field_validator("record_id", "region", "device_type")
    @classmethod
    def strip_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("value cannot be blank")
        return value


class BatchPredictionRequest(BaseModel):
    records: list[CustomerRecord] = Field(min_length=1, max_length=500)


class PredictionResponse(BaseModel):
    record_id: str
    probability: float
    predicted_class: int
    risk_band: str
    model_version: str
    created_at: datetime


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    processed: int
