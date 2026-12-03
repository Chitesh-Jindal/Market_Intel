"""Directional signal classification and non-blocking historical reliability scoring."""

from __future__ import annotations

import math
from typing import Mapping, Tuple

# A narrow neutral band around the validation-selected decision threshold
# avoids forcing a BUY/SELL label when the model is only marginally on one side.
NEUTRAL_MARGIN = 0.025

HOLDOUT_BASELINE_TOLERANCE = 0.01
WALK_FORWARD_BASELINE_TOLERANCE = 0.01
MIN_BALANCED_ACCURACY = 0.51
MIN_ROC_AUC = 0.51


def evaluate_historical_reliability(
    test_metrics: Mapping[str, float],
    baseline_metrics: Mapping[str, float],
    walk_forward_summary: Mapping[str, float],
) -> Tuple[int, str, dict[str, bool]]:
    """Return a 0–5 evidence score, qualitative status, and individual checks.

    Reliability is deliberately diagnostic rather than a hard gate. A single
    failed holdout or walk-forward check must not erase the model's current
    directional output.
    """
    valid_folds = int(walk_forward_summary.get("Folds", 0))
    folds_required = max(2, math.ceil(valid_folds / 2))

    checks = {
        "Holdout accuracy is within 1 percentage point of baseline": (
            float(test_metrics["Accuracy"])
            >= float(baseline_metrics["Baseline Accuracy"]) - HOLDOUT_BASELINE_TOLERANCE
        ),
        "Walk-forward mean accuracy is within 1 percentage point of baseline": (
            float(walk_forward_summary["Mean Test Accuracy"])
            >= float(walk_forward_summary["Mean Baseline Accuracy"])
            - WALK_FORWARD_BASELINE_TOLERANCE
        ),
        f"Mean balanced accuracy is at least {MIN_BALANCED_ACCURACY:.2f}": (
            float(walk_forward_summary["Mean Balanced Accuracy"])
            >= MIN_BALANCED_ACCURACY
        ),
        f"Mean ROC-AUC is at least {MIN_ROC_AUC:.2f}": (
            float(walk_forward_summary["Mean ROC-AUC"]) >= MIN_ROC_AUC
        ),
        f"At least {folds_required} of {valid_folds} valid folds beat baseline": (
            valid_folds >= 2
            and int(walk_forward_summary["Folds Beating Baseline"]) >= folds_required
        ),
    }

    score = sum(checks.values())
    if score >= 4:
        status = "Strong historical support"
    elif score >= 2:
        status = "Mixed historical evidence"
    else:
        status = "Weak historical evidence"

    return score, status, checks


def get_signal_thresholds(validation_threshold: float) -> Tuple[float, float]:
    """Create a narrow neutral band around the validation-selected threshold."""
    threshold = float(validation_threshold)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("validation_threshold must be between 0 and 1.")

    buy_threshold = round(min(1.0, threshold + NEUTRAL_MARGIN), 6)
    sell_threshold = round(max(0.0, threshold - NEUTRAL_MARGIN), 6)
    return buy_threshold, sell_threshold


def classify_signal(
    probability: float,
    validation_threshold: float,
) -> Tuple[str, str]:
    """Classify probability as BUY, SELL/AVOID, or HOLD using the neutral band."""
    probability = float(probability)
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be between 0 and 1.")

    buy_threshold, sell_threshold = get_signal_thresholds(validation_threshold)

    if probability >= buy_threshold:
        return (
            "BUY SIGNAL",
            f"The probability is at least {buy_threshold:.1%}, above the neutral band.",
        )
    if probability <= sell_threshold:
        return (
            "SELL / AVOID",
            f"The probability is at most {sell_threshold:.1%}, below the neutral band.",
        )
    return (
        "HOLD",
        f"The probability falls inside the neutral band ({sell_threshold:.1%}–{buy_threshold:.1%}).",
    )
