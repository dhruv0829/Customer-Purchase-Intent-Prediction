"""Load and validate the source session dataset."""

import logging
from pathlib import Path

import pandas as pd

from ml.config import CONFIG, REQUIRED_COLUMNS

logger = logging.getLogger(__name__)


def load_sessions(path: Path | None = None) -> pd.DataFrame:
    """Read sessions, check schema, missing values, duplicate rows, and target domain."""
    source = path or CONFIG.data_path
    if not source.is_file():
        raise FileNotFoundError(f"Session dataset not found: {source}")
    frame = pd.read_csv(source)
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Session dataset is missing required columns: {missing}")
    if frame.empty:
        raise ValueError("Session dataset contains no rows")
    if frame[REQUIRED_COLUMNS].isna().any().any():
        counts = frame[REQUIRED_COLUMNS].isna().sum()
        raise ValueError(f"Session dataset has missing values: {counts[counts > 0].to_dict()}")
    if frame.duplicated().any():
        raise ValueError(f"Session dataset contains {int(frame.duplicated().sum())} duplicate rows")
    if not set(frame[CONFIG.target].unique()).issubset({0, 1}):
        raise ValueError("Converted must contain only binary values 0 and 1")
    if len(frame) != 12000:
        logger.warning("Expected about 12,000 sessions; received %d", len(frame))
    logger.info(
        "Loaded %d sessions with purchase rate %.3f", len(frame), frame[CONFIG.target].mean()
    )
    return frame
