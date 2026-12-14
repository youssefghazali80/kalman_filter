import unittest
from pathlib import Path

import numpy as np

from solution import correction_step, prediction_step, kalman_filter


class KalmanChecks(unittest.TestCase):
    def test_prediction_with_identity_transition(self):
        mean = np.array([[2.0], [-1.0]])
        covariance = np.eye(2)
        predicted, predicted_cov = prediction_step(
            mean, np.eye(2), covariance, 0.1 * np.eye(2)
        )
        np.testing.assert_allclose(predicted, mean)
        np.testing.assert_allclose(predicted_cov, 1.1 * np.eye(2))

    def test_correction_moves_toward_measurement(self):
        mean, covariance = correction_step(
            np.zeros((2, 1)), np.eye(2), 0.5 * np.eye(2),
            np.eye(2), np.array([4.0, -2.0])
        )
        np.testing.assert_allclose(mean, [[2.0], [-1.0]])
        np.testing.assert_allclose(covariance, 0.5 * np.eye(2))

    def test_missing_observation_uses_prediction(self):
        means, _ = kalman_filter(
            np.zeros((6, 1)), np.eye(6), np.eye(6),
            np.eye(6)[:2], np.eye(2), np.array([[np.nan, np.nan]])
        )
        np.testing.assert_allclose(means[0], np.zeros((6, 1)))

    def test_bundled_dataset(self):
        dataset = Path(__file__).resolve().parents[1] / "data" / "data" / "observations.npy"
        observations = np.load(dataset, allow_pickle=False)
        self.assertEqual(observations.ndim, 2)
        self.assertEqual(observations.shape[1], 2)


if __name__ == "__main__":
    unittest.main()
