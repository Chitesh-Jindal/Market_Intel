import unittest

from market_intel.signals import (
    classify_signal,
    evaluate_historical_reliability,
    get_signal_thresholds,
)


class ReliabilityGateTests(unittest.TestCase):
    def setUp(self):
        self.test_metrics = {"Accuracy": 0.54}
        self.baseline_metrics = {"Baseline Accuracy": 0.55}
        self.walk_forward = {
            "Folds": 4,
            "Mean Test Accuracy": 0.545,
            "Mean Baseline Accuracy": 0.55,
            "Mean Balanced Accuracy": 0.51,
            "Mean ROC-AUC": 0.51,
            "Folds Beating Baseline": 2,
        }

    def test_borderline_metrics_pass_relaxed_gate(self):
        passed, checks = evaluate_historical_reliability(
            self.test_metrics, self.baseline_metrics, self.walk_forward
        )
        self.assertTrue(passed)
        self.assertTrue(all(checks.values()))

    def test_failed_walk_forward_fold_requirement_blocks_gate(self):
        summary = dict(self.walk_forward, **{"Folds Beating Baseline": 1})
        passed, checks = evaluate_historical_reliability(
            self.test_metrics, self.baseline_metrics, summary
        )
        self.assertFalse(passed)
        self.assertFalse(checks["At least 2 of 4 valid folds beat baseline"])

    def test_failed_balanced_accuracy_blocks_gate(self):
        summary = dict(self.walk_forward, **{"Mean Balanced Accuracy": 0.50})
        passed, _ = evaluate_historical_reliability(
            self.test_metrics, self.baseline_metrics, summary
        )
        self.assertFalse(passed)


class SignalThresholdTests(unittest.TestCase):
    def test_default_bands_are_55_and_45_percent(self):
        self.assertEqual(get_signal_thresholds(0.50), (0.55, 0.45))

    def test_validation_threshold_can_make_buy_band_stricter(self):
        self.assertEqual(get_signal_thresholds(0.575), (0.575, 0.45))

    def test_validation_threshold_can_make_sell_band_stricter(self):
        self.assertEqual(get_signal_thresholds(0.425), (0.55, 0.425))

    def test_buy_sell_and_hold_actions(self):
        self.assertEqual(classify_signal(0.56, 0.50, True)[0], "BUY SIGNAL")
        self.assertEqual(classify_signal(0.44, 0.50, True)[0], "SELL / AVOID")
        self.assertEqual(classify_signal(0.50, 0.50, True)[0], "HOLD")
        self.assertTrue(classify_signal(0.70, 0.50, False)[0].startswith("HOLD"))

    def test_demo_mode_shows_model_direction_even_when_gate_fails(self):
        self.assertTrue(
            classify_signal(0.70, 0.50, False, presentation_mode=True)[0].startswith("DEMO BUY")
        )
        self.assertTrue(
            classify_signal(0.30, 0.50, False, presentation_mode=True)[0].startswith("DEMO SELL")
        )

    def test_demo_mode_uses_fixed_half_probability_boundary(self):
        self.assertTrue(
            classify_signal(0.50, 0.60, False, presentation_mode=True)[0].startswith("DEMO BUY")
        )


if __name__ == "__main__":
    unittest.main()
