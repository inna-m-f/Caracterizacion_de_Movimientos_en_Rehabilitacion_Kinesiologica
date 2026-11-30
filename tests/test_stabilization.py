"""Pruebas unitarias para la estabilización 2D de video (Etapa 3)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from kinepose.config import StabilizationConfig
from kinepose.pipeline.stabilization import estabilizar_video


def _create_shaky_video(path: Path, n_frames: int = 45, w: int = 320, h: int = 240) -> None:
    """Genera un video sintético con textura rica y vibración sinusoidal conocida."""
    rng = np.random.default_rng(42)
    base = np.full((h + 60, w + 60, 3), 210, dtype=np.uint8)
    for _ in range(90):
        x, y = int(rng.integers(20, w + 40)), int(rng.integers(20, h + 40))
        r = int(rng.integers(5, 16))
        color = tuple(int(c) for c in rng.integers(20, 140, size=3))
        cv2.circle(base, (x, y), r, color, -1)

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
    for i in range(n_frames):
        dx = int(round(10.0 * np.sin(i * 1.4)))
        dy = int(round(8.0 * np.cos(i * 1.7)))
        crop = base[30 + dy : 30 + dy + h, 30 + dx : 30 + dx + w]
        writer.write(crop)
    writer.release()


def test_stabilization_reduces_camera_jitter(tmp_path: Path):
    shaky = tmp_path / "shaky.mp4"
    out = tmp_path / "stable.mp4"
    _create_shaky_video(shaky)

    report = estabilizar_video(
        shaky,
        out,
        cfg=StabilizationConfig(smoothing_radius=12, border_crop_pct=0.04, max_width_process=320),
        mode="always",
    )
    assert report["applied"] is True
    assert out.exists()
    assert report["desp_p95_before_pct"] > 0.5
    assert report["desp_p95_after_pct"] < report["desp_p95_before_pct"]
    assert report["reduction_pct"] > 40.0
