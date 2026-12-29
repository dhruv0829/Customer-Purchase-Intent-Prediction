"""Typed, single-source settings for the reproducible training workflow."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ProjectConfig:
    data_path: Path = ROOT / "data" / "ecommerce_sessions.csv"
    target: str = "Converted"
    random_seed: int = 42
    test_size: float = 0.2
    cv_folds: int = 5
    target_precision_label: str = "Purchase"


CONFIG = ProjectConfig()
CATEGORICAL_COLUMNS = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]
NUMERIC_COLUMNS = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "SpecialDay",
]
REQUIRED_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS + ["PageValues", CONFIG.target]
