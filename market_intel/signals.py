"""Probability-based action rules and historical reliability screening."""

from __future__ import annotations

import math
from typing import Mapping, Tuple

# Softer action bands retain a neutral zone instead of turning every prediction
# into a trade. The validation-selected threshold may make either band stricter.
BUY_PROBABILITY_FLOOR = 0.55
SELL_PROBABILITY_CEILING = 0.45

# Historical screening tolerances. Accuracy may be marginally below a naive
# majority baseline, but repeated discrimination metrics must remain above chance.
HOLDOUT_BASELINE_TOLERANCE = 0.01
WALK_FORWARD_BASELINE_TOLERANCE = 0.01
MIN_BALANCED_ACCURACY = 0.51
MIN_ROC_AUC = 0.51


def evaluate_historical_reliability(
    test_metrics: Mapping[str, float],
    baseline_metrics: Mapping[str, float],
    walk_forward_summary: Mapping[str, float],
) -> Tuple[bool, dict[str, bool]]:
    """Return an overall screening decision and transparent individual checks."""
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
    return all(checks.values()), checks


def get_signal_thresholds(validation_threshold: float) -> Tuple[float, float]:
    """Combine the validation-selected threshold with softer 55%/45% action bands."""
    threshold = float(validation_threshold)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("validation_threshold must be between 0 and 1.")

    buy_threshold = max(BUY_PROBABILITY_FLOOR, threshold)
    sell_threshold = min(SELL_PROBABILITY_CEILING, threshold)
    return buy_threshold, sell_threshold


def classify_signal(
    probability: float,
    validation_threshold: float,
    historical_edge_confirmed: bool,
    presentation_mode: bool = False,
) -> Tuple[str, str]:
    """Classify the latest estimate; optional demo mode bypasses the reliability gate."""
    probability = float(probability)
    if not 0.0 <= probability <= 1.0:
        raise ValueError("probability must be between 0 and 1.")

    if presentation_mode:
        if probability >= 0.50:
            return (
                "DEMO BUY — MODEL DIRECTION ONLY",
                "The model probability is at least 50%. This presentation-only label bypasses historical reliability checks and is not a validated trading signal.",
            )
        return (
            "DEMO SELL — MODEL DIRECTION ONLY",
            "The model probability is below 50%. This presentation-only label bypasses historical reliability checks and is not a validated trading signal.",
        )

    buy_threshold, sell_threshold = get_signal_thresholds(validation_threshold)

    if not historical_edge_confirmed:
        return (
            "HOLD — INSUFFICIENT HISTORICAL EVIDENCE",
            "At least one historical reliability check failed. Treat the direction estimate as experimental.",
        )
    if probability >= buy_threshold:
        return (
            "BUY SIGNAL",
            f"The probability meets the BUY boundary of {buy_threshold:.1%}.",
        )
    if probability <= sell_threshold:
        return (
            "SELL / AVOID",
            f"The probability meets the SELL / AVOID boundary of {sell_threshold:.1%}.",
        )
    return (
        "HOLD",
        f"The probability is between the BUY ({buy_threshold:.1%}) and SELL ({sell_threshold:.1%}) boundaries.",
    )
