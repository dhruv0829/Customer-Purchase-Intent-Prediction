"""Deterministic behavioral feature engineering for training pipelines."""

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class BehavioralFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add simple engagement ratios while retaining the supplied raw columns."""

    def fit(self, frame: pd.DataFrame, y=None):
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy()
        page_counts = ["Administrative", "Informational", "ProductRelated"]
        durations = ["Administrative_Duration", "Informational_Duration", "ProductRelated_Duration"]
        result["TotalPages"] = result[page_counts].sum(axis=1)
        result["TotalPageDuration"] = result[durations].sum(axis=1)
        safe_pages = result["TotalPages"].clip(lower=1)
        safe_duration = result["TotalPageDuration"].clip(lower=1)
        result["AverageTimePerPage"] = result["TotalPageDuration"] / safe_pages
        result["ProductPageShare"] = result["ProductRelated"] / safe_pages
        result["ProductDurationShare"] = result["ProductRelated_Duration"] / safe_duration
        return result
