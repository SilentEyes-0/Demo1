import unittest

from liveness.config import AppConfig
from liveness.scorer import LivenessResult, LivenessScorer


class TestLivenessScorer(unittest.TestCase):
    def setUp(self) -> None:
        self.config = AppConfig()
        self.config.liveness_threshold = 0.5
        self.scorer = LivenessScorer(self.config)

    def test_low_motion_is_spoof(self) -> None:
        result = self.scorer.compute(
            d=0.1, mu=0.05, sigma2=0.01,
            edge_score=0.0, texture_score=0.0, consistency_score=0.0,
        )
        self.assertFalse(result.is_live)
        self.assertLess(result.score, 0.5)

    def test_high_motion_is_live(self) -> None:
        result = self.scorer.compute(
            d=5.0, mu=3.0, sigma2=1.5,
            edge_score=0.0, texture_score=0.0, consistency_score=0.0,
        )
        self.assertTrue(result.is_live)
        self.assertGreater(result.score, 0.5)

    def test_edge_penalty_reduces_score(self) -> None:
        base = self.scorer.compute(
            d=3.0, mu=2.0, sigma2=1.0,
            edge_score=0.0, texture_score=0.0, consistency_score=0.0,
        )
        self.scorer.reset()
        penalized = self.scorer.compute(
            d=3.0, mu=2.0, sigma2=1.0,
            edge_score=0.8, texture_score=0.0, consistency_score=0.0,
        )
        self.assertGreaterEqual(base.score_raw, penalized.score_raw)

    def test_texture_penalty_reduces_score(self) -> None:
        base = self.scorer.compute(
            d=3.0, mu=2.0, sigma2=1.0,
            edge_score=0.0, texture_score=0.0, consistency_score=0.0,
        )
        self.scorer.reset()
        penalized = self.scorer.compute(
            d=3.0, mu=2.0, sigma2=1.0,
            edge_score=0.0, texture_score=0.1, consistency_score=0.0,
        )
        self.assertGreaterEqual(base.score_raw, penalized.score_raw)

    def test_smoothing_over_time(self) -> None:
        self.scorer.reset()
        r1 = self.scorer.compute(5.0, 3.0, 1.5, 0.0, 0.0, 0.0)
        r2 = self.scorer.compute(5.0, 3.0, 1.5, 0.0, 0.0, 0.0)
        r3 = self.scorer.compute(5.0, 3.0, 1.5, 0.0, 0.0, 0.0)
        self.assertAlmostEqual(r3.score, r3.score_raw, places=2)

    def test_score_bounds(self) -> None:
        result = self.scorer.compute(
            d=100.0, mu=100.0, sigma2=100.0,
            edge_score=0.0, texture_score=0.0, consistency_score=0.0,
        )
        self.assertLessEqual(result.score, 1.0)
        self.assertGreaterEqual(result.score, 0.0)

        self.scorer.reset()
        result = self.scorer.compute(
            d=0.0, mu=0.0, sigma2=0.0,
            edge_score=0.0, texture_score=0.0, consistency_score=0.0,
        )
        self.assertGreaterEqual(result.score, 0.0)

    def test_threshold_crossing(self) -> None:
        config = AppConfig()
        config.liveness_threshold = 0.5
        scorer = LivenessScorer(config)

        result = scorer.compute(1.0, 0.5, 0.2, 0.0, 0.0, 0.0)
        self.assertFalse(result.is_live)

        scorer.reset()
        result = scorer.compute(6.0, 4.0, 2.0, 0.0, 0.0, 0.0)
        self.assertTrue(result.is_live)

    def test_all_components_present(self) -> None:
        result = self.scorer.compute(
            d=4.0, mu=2.0, sigma2=1.0,
            edge_score=0.1, texture_score=0.5, consistency_score=0.6,
        )
        self.assertGreater(result.d_component, 0.0)
        self.assertGreater(result.mu_component, 0.0)
        self.assertGreater(result.sigma2_component, 0.0)
        self.assertGreater(result.edge_artifact_score, 0.0)
        self.assertGreater(result.texture_score, 0.0)
        self.assertGreater(result.consistency_score, 0.0)


if __name__ == "__main__":
    unittest.main()
