"""Checks for the reusable source-data and feature-engineering workflow."""

from ml.data import load_sessions
from ml.features import BehavioralFeatureEngineer
from ml.config import CONFIG
from ml.train import build_pipeline
from sklearn.linear_model import LogisticRegression


def test_project_dataset_passes_loader_checks():
    frame = load_sessions()
    assert len(frame) == 12000
    assert set(frame["Converted"].unique()) == {0, 1}


def test_behavior_features_are_deterministic_and_well_defined():
    import pandas as pd

    frame = pd.DataFrame(
        {
            "Administrative": [1, 0],
            "Informational": [1, 0],
            "ProductRelated": [2, 0],
            "Administrative_Duration": [10.0, 0.0],
            "Informational_Duration": [20.0, 0.0],
            "ProductRelated_Duration": [30.0, 0.0],
        }
    )
    result = BehavioralFeatureEngineer().fit_transform(frame)
    assert result["TotalPages"].tolist() == [4, 0]
    assert result["AverageTimePerPage"].tolist() == [15.0, 0.0]
    assert result["ProductPageShare"].tolist() == [0.5, 0.0]


def test_shared_preprocessing_pipeline_fits_and_predicts():
    frame = load_sessions().sample(120, random_state=19)
    features = [column for column in frame.columns if column not in {CONFIG.target, "PageValues"}]
    pipeline = build_pipeline(LogisticRegression(max_iter=300), features)
    pipeline.fit(frame[features], frame[CONFIG.target])
    probabilities = pipeline.predict_proba(frame[features].head(3))[:, 1]
    assert probabilities.shape == (3,)
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
