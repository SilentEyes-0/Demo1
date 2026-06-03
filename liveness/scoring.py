from dataclasses import dataclass

from .motion import MotionStats


@dataclass
class LivenessDecision:
    score: float
    is_live: bool


class LivenessScorer:
    def __init__(self, threshold: float) -> None:
        self.threshold = threshold

    @staticmethod
    def _clamp01(value: float) -> float:
        if value < 0.0:
            return 0.0
        if value > 1.0:
            return 1.0
        return value

    def score(
        self,
        blink_count: int,
        landmark_motion: float,
        motion_stats: MotionStats,
        breathing_present: bool,
    ) -> LivenessDecision:
        blink_component = self._clamp01(blink_count / 3.0)
        landmark_component = self._clamp01(landmark_motion / 3.5)
        mean_motion_component = self._clamp01(motion_stats.mean_motion / 1.2)
        variance_component = self._clamp01(motion_stats.motion_variance / 1.0)
        energy_component = self._clamp01(motion_stats.motion_energy / 2.0)
        breathing_component = 1.0 if breathing_present else 0.0

        score = (
            0.25 * blink_component
            + 0.20 * landmark_component
            + 0.18 * mean_motion_component
            + 0.12 * variance_component
            + 0.10 * energy_component
            + 0.15 * breathing_component
        )
        return LivenessDecision(score=score, is_live=score >= self.threshold)
