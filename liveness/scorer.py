from dataclasses import dataclass
from typing import List

import numpy as np

from .config import AppConfig


@dataclass
class LivenessResult:
    score: float = 0.0
    is_live: bool = False
    score_raw: float = 0.0
    d_component: float = 0.0
    mu_component: float = 0.0
    sigma2_component: float = 0.0
    edge_artifact_score: float = 0.0
    texture_score: float = 0.0
    consistency_score: float = 0.0


class LivenessScorer:
    def __init__(self, config: AppConfig) -> None:
        self._threshold = config.liveness_threshold
        self._alpha = config.smoothing_alpha
        self._d_norm = config.d_norm_factor
        self._mu_norm = config.mu_norm_factor
        self._sigma2_norm = config.sigma2_norm_factor
        self._smoothed_score: float = 0.0
        self._history: List[float] = []
        self._history_max: int = 5

    def compute(self,
                d: float,
                mu: float,
                sigma2: float,
                edge_score: float,
                texture_score: float,
                consistency_score: float,
                ) -> LivenessResult:
        result = LivenessResult()

        d_norm = min(d / self._d_norm if self._d_norm > 0 else 0.0, 1.0)
        mu_norm = min(mu / self._mu_norm if self._mu_norm > 0 else 0.0, 1.0)
        sigma2_norm = min(sigma2 / self._sigma2_norm if self._sigma2_norm > 0 else 0.0, 1.0)

        result.d_component = d_norm
        result.mu_component = mu_norm
        result.sigma2_component = sigma2_norm

        motion_score = (d_norm + mu_norm + sigma2_norm) / 3.0

        anti_spoof_penalty = 0.0
        anti_spoof_count = 0

        if edge_score > 0:
            if edge_score > 0.3:
                anti_spoof_penalty += 0.15
            else:
                anti_spoof_penalty += edge_score * 0.5
            anti_spoof_count += 1

        if texture_score > 0:
            texture_quality = texture_score
            if texture_quality < 0.3:
                anti_spoof_penalty += 0.2 * (1.0 - texture_quality)
            anti_spoof_count += 1

        if consistency_score > 0:
            if consistency_score < 0.3:
                anti_spoof_penalty += 0.1
            anti_spoof_count += 1

        if anti_spoof_count > 0:
            anti_spoof_penalty /= float(anti_spoof_count)

        result.edge_artifact_score = edge_score
        result.texture_score = texture_score
        result.consistency_score = consistency_score

        raw_score = motion_score * (1.0 - anti_spoof_penalty * 0.5)
        raw_score = max(0.0, min(raw_score, 1.0))

        result.score_raw = raw_score

        self._history.append(raw_score)
        if len(self._history) > self._history_max:
            self._history.pop(0)

        if len(self._history) >= 3:
            smoothed = float(np.median(self._history))
        else:
            smoothed = raw_score

        if self._smoothed_score == 0.0:
            self._smoothed_score = smoothed
        else:
            self._smoothed_score = (self._alpha * self._smoothed_score
                                    + (1.0 - self._alpha) * smoothed)

        result.score = self._smoothed_score
        result.is_live = self._smoothed_score >= self._threshold

        return result

    def reset(self) -> None:
        self._smoothed_score = 0.0
        self._history.clear()
