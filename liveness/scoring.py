from dataclasses import dataclass

from .motion import MotionStats


@dataclass
class LivenessDecision:
    score: float
    is_live: bool


class LivenessScorer:
    BLINK_NORM = 3.0
    LANDMARK_MOTION_NORM = 3.5
    MEAN_MOTION_NORM = 1.2
    MOTION_VARIANCE_NORM = 1.0
    MOTION_ENERGY_NORM = 2.0

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold
        self._weights = (0.25, 0.20, 0.18, 0.12, 0.10, 0.15)
        if abs(sum(self._weights) - 1.0) > 1e-9:
            raise ValueError("Liveness weights must sum to 1.0")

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
        blink_component = self._clamp01(blink_count / self.BLINK_NORM)
        landmark_component = self._clamp01(landmark_motion / self.LANDMARK_MOTION_NORM)
        mean_motion_component = self._clamp01(motion_stats.mean_motion / self.MEAN_MOTION_NORM)
        variance_component = self._clamp01(motion_stats.motion_variance / self.MOTION_VARIANCE_NORM)
        energy_component = self._clamp01(motion_stats.motion_energy / self.MOTION_ENERGY_NORM)
        breathing_component = 1.0 if breathing_present else 0.0

        score = (
            self._weights[0] * blink_component
            + self._weights[1] * landmark_component
            + self._weights[2] * mean_motion_component
            + self._weights[3] * variance_component
            + self._weights[4] * energy_component
            + self._weights[5] * breathing_component
        )
        return LivenessDecision(score=score, is_live=score >= self.threshold)
