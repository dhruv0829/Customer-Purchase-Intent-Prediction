"""API payload contract tests for the two distinct scoring modes."""

import pytest
from pydantic import ValidationError

from backend.schemas import FullSessionRequest, RealtimeRequest

BASE = {
    "Administrative": 1,
    "Administrative_Duration": 10.0,
    "Informational": 0,
    "Informational_Duration": 0.0,
    "ProductRelated": 10,
    "ProductRelated_Duration": 200.0,
    "BounceRates": 0.02,
    "ExitRates": 0.04,
    "SpecialDay": 0.0,
    "Month": "Nov",
    "OperatingSystems": 2,
    "Browser": 2,
    "Region": 1,
    "TrafficType": 2,
    "VisitorType": "Returning_Visitor",
    "Weekend": False,
}


def test_realtime_schema_accepts_features_without_pagevalues():
    assert "PageValues" not in RealtimeRequest.model_validate(BASE).model_dump()


def test_realtime_schema_forbids_pagevalues():
    with pytest.raises(ValidationError):
        RealtimeRequest.model_validate({**BASE, "PageValues": 5.0})


def test_full_session_requires_pagevalues():
    with pytest.raises(ValidationError):
        FullSessionRequest.model_validate(BASE)
    assert FullSessionRequest.model_validate({**BASE, "PageValues": 5.0}).PageValues == 5.0


def test_invalid_category_is_rejected():
    with pytest.raises(ValidationError):
        RealtimeRequest.model_validate({**BASE, "Month": "NotAMonth"})
