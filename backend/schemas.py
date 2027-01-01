"""Validated API schemas for the two separate scoring interfaces."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class SessionFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")
    Administrative: int = Field(ge=0, le=100)
    Administrative_Duration: float = Field(ge=0, le=10000)
    Informational: int = Field(ge=0, le=100)
    Informational_Duration: float = Field(ge=0, le=10000)
    ProductRelated: int = Field(ge=0, le=500)
    ProductRelated_Duration: float = Field(ge=0, le=30000)
    BounceRates: float = Field(ge=0, le=1)
    ExitRates: float = Field(ge=0, le=1)
    SpecialDay: float = Field(ge=0, le=1)
    Month: Literal["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    OperatingSystems: int = Field(ge=1, le=8)
    Browser: int = Field(ge=1, le=13)
    Region: int = Field(ge=1, le=9)
    TrafficType: int = Field(ge=1, le=20)
    VisitorType: Literal["Returning_Visitor", "New_Visitor", "Other"]
    Weekend: bool


class RealtimeRequest(SessionFeatures):
    """Session data without PageValues."""


class FullSessionRequest(SessionFeatures):
    """Session data including required PageValues."""

    PageValues: float = Field(ge=0, le=1000)


class Contribution(BaseModel):
    feature: str
    contribution: float


class LocalExplanationResponse(BaseModel):
    method: str
    status: str
    contributions: list[Contribution]


class PredictionResponse(BaseModel):
    model_variant: Literal["with_pagevalues", "without_pagevalues"]
    purchase_probability: float
    threshold: float
    predicted_purchase: bool
    likelihood_band: str
    explanation_method: str
    explanation_status: str
    explanation: list[Contribution]
