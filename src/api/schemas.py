"""Pydantic request/response schemas for the churn API."""

from typing import Optional

from pydantic import BaseModel, Field


class CustomerRecord(BaseModel):
    gender: str = Field(..., example="Female")
    SeniorCitizen: int = Field(..., ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(..., ge=0)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float


class PredictionResponse(BaseModel):
    churn: int
    probability: float
    model_version: Optional[str] = None
