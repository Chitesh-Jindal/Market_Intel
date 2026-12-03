import unittest

from market_intel.signals import (
    classify_signal,
    evaluate_historical_reliability,
    get_signal_thresholds,
)


class ReliabilityScoreTests(unittest.TestCase):
    def setUp(self):
        self.test_metrics = {"Accuracy": 0.539}
        self.baseline_metrics = {"Baseline Accuracy": 0.55}
        self.walk_forward = {
            "Folds": 4,
            "Mean Test Accuracy": 0.545,
            "Mean Baseline Accuracy": 0.55,
            "Mean Balanced Accuracy": 0.51,
            "Mean ROC-AUC": 0.51,
            "Folds Beating Baseline": 2,
        }

    def test_all_five_checks_produce_strong_support(self):
        test = {"Accuracy": 0.56}
        baseline = {"Baseline Accuracy": 0.55}
        wf = dict(self.walk_forward, **{
            "Mean Test Accuracy": 0.56,
            "Folds Beating Baseline": 3,
        })
        score, status, checks = evaluate_historical_reliability(test, baseline, wf)
        self.assertEqual(score, 5)
        self.assertEqual(status, "Strong historical support")
        self.assertTrue(all(checks.values()))

    def test_one_failed_holdout_check_does_not_make_all_support_fail(self):
        score, status, checks = evaluate_historical_reliability(
            self.test_metrics, self.baseline_metrics, self.walk_forward
        )
        self.assertEqual(score, 4)
        self.assertEqual(status, "Strong historical support")
        self.assertFalse(checks["Holdout accuracy is within 1 percentage point of baseline"])

    def test_zero_checks_give_weak_support(self):
        test = {"Accuracy": 0.40}
        wf = dict(self.walk_forward, **{
            "Mean Test Accuracy": 0.40,
            "Mean Balanced Accuracy": 0.48,
            "Mean ROC-AUC": 0.49,
            "Folds Beating Baseline": 0,
        })
        score, status, _ = evaluate_historical_reliability(
            test, self.baseline_metrics, wf
        )
        self.assertEqual(score, 0)
        self.assertEqual(status, "Weak historical evidence")


class SignalThresholdTests(unittest.TestCase):
    def test_neutral_band_is_around_validation_threshold(self):
        self.assertEqual(get_signal_thresholds(0.50), (0.525, 0.475))

    def test_threshold_shifts_both_boundaries(self):
        self.assertEqual(get_signal_thresholds(0.575), (0.60, 0.55))
        self.assertEqual(get_signal_thresholds(0.425), (0.45, 0.40))

    def test_three_distinct_actions_are_available(self):
        self.assertEqual(classify_signal(0.56, 0.50)[0], "BUY SIGNAL")
        self.assertEqual(classify_signal(0.44, 0.50)[0], "SELL / AVOID")
        self.assertEqual(classify_signal(0.50, 0.50)[0], "HOLD")

    def test_directional_signal_is_not_blocked_by_reliability_score(self):
        # Reliability is computed and shown separately; classification depends
        # only on the current probability and validation-selected threshold.
        self.assertEqual(classify_signal(0.70, 0.50)[0], "BUY SIGNAL")
        self.assertEqual(classify_signal(0.30, 0.50)[0], "SELL / AVOID")

    def test_probability_must_be_valid(self):
        with self.assertRaises(ValueError):
            classify_signal(1.2, 0.50)


if __name__ == "__main__":
    unittest.main()
