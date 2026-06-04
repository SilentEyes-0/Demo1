from typing import Tuple

import cv2
import numpy as np

from .config import AppConfig
from .scorer import LivenessResult


class OverlayRenderer:
    _COLOR_GREEN = (0, 200, 0)
    _COLOR_RED = (0, 0, 200)
    _COLOR_WHITE = (255, 255, 255)
    _COLOR_CYAN = (200, 200, 0)
    _COLOR_YELLOW = (0, 200, 200)

    def __init__(self, config: AppConfig) -> None:
        pass

    def render(self,
               display: np.ndarray,
               result: LivenessResult,
               fps: float,
               face_count: int,
               proc_time_ms: float,
               d: float,
               mu: float,
               sigma2: float,
               ) -> np.ndarray:
        overlay = display.copy()
        color = self._COLOR_GREEN if result.is_live else self._COLOR_RED
        status = "LIVE" if result.is_live else "SPOOF"

        h, w = overlay.shape[:2]
        panel_x = w - 320
        panel_y = 10
        panel_h = 200
        panel_w = 310

        sub = overlay[panel_y:panel_y + panel_h, panel_x:panel_x + panel_w]
        bg = np.full_like(sub, (20, 20, 20), dtype=np.uint8)
        cv2.addWeighted(bg, 0.7, sub, 0.3, 0, sub)

        y_offset = panel_y + 25
        line_h = 22
        font = cv2.FONT_HERSHEY_SIMPLEX
        fs = 0.45

        def put(text: str, col: Tuple[int, int, int] = self._COLOR_WHITE) -> None:
            nonlocal y_offset
            cv2.putText(overlay, text, (panel_x + 10, y_offset),
                        font, fs, col, 1, cv2.LINE_AA)
            y_offset += line_h

        status_color = self._COLOR_GREEN if result.is_live else self._COLOR_RED
        put(f"STATUS: {status}", status_color)
        put(f"Score: {result.score:.3f}", self._COLOR_CYAN)
        put(f"D (disp): {d:.2f} px", self._COLOR_WHITE)
        put(f"Mu (mean): {mu:.2f} px", self._COLOR_WHITE)
        put(f"Sigma2 (var): {sigma2:.2f} px", self._COLOR_WHITE)
        put(f"Faces: {face_count}", self._COLOR_YELLOW)
        put(f"FPS: {fps:.1f}", self._COLOR_YELLOW)
        put(f"Proc: {proc_time_ms:.1f} ms", self._COLOR_YELLOW)

        if result.edge_artifact_score > 0:
            put(f"Edge: {result.edge_artifact_score:.2f}", self._COLOR_WHITE)
        if result.texture_score > 0:
            put(f"Texture: {result.texture_score:.2f}", self._COLOR_WHITE)
        if result.consistency_score > 0:
            put(f"Consist: {result.consistency_score:.2f}", self._COLOR_WHITE)

        bar_x = panel_x + 10
        bar_y = y_offset + 10
        bar_w = 290
        bar_h = 16

        bg_rect = np.zeros((bar_h, bar_w, 3), dtype=np.uint8)
        cv2.rectangle(bg_rect, (0, 0), (bar_w, bar_h), (40, 40, 40), -1)
        overlay[bar_y:bar_y + bar_h, bar_x:bar_x + bar_w] = bg_rect

        fill_w = int(bar_w * min(result.score, 1.0))
        if fill_w > 0:
            bar_color = self._COLOR_GREEN if result.is_live else self._COLOR_RED
            overlay[bar_y:bar_y + bar_h, bar_x:bar_x + fill_w] = bar_color

        cv2.putText(overlay, f"{result.score:.2f}",
                    (bar_x + bar_w // 2 - 20, bar_y + bar_h - 3),
                    font, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.rectangle(overlay, (panel_x, panel_y),
                      (panel_x + panel_w, panel_y + panel_h),
                      (100, 100, 100), 1)

        return overlay
