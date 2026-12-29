"""Create readable class-level reports from saved holdout prediction records."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import classification_report

ROOT = Path(__file__).resolve().parents[1]


def write_classification_report(run_id: str) -> Path:
    """Write detailed reports for every model/feature variant in one run."""
    folder = ROOT / "reports" / "experiments"
    source = folder / f"holdout_predictions_{run_id}.csv"
    if not source.is_file():
        raise FileNotFoundError(f"Prediction record not found: {source}")
    predictions = pd.read_csv(source)
    blocks = [f"Six-classifier holdout classification reports\nRun: {run_id}\n"]
    for (variant, model), group in predictions.groupby(["variant", "model"], sort=False):
        report = classification_report(
            group["actual"],
            group["predicted"],
            labels=[0, 1],
            target_names=["No purchase", "Purchase"],
            digits=4,
            zero_division=0,
        )
        blocks.append(f"{variant} | {model}\n{report}")
    output = folder / f"classification_reports_{run_id}.txt"
    output.write_text("\n\n".join(blocks), encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    print(write_classification_report(parser.parse_args().run_id))
