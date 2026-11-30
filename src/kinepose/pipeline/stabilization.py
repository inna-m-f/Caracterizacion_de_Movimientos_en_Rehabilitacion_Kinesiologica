"""Módulo de estabilización 2D de video para grabaciones clínicas con cámara inestable.

Diseño orientado a rehabilitación kinesiológica:
- Usa transformación rígida parcial 2D (traslación dx, dy + rotación da) estimada
  mediante flujo óptico Lucas-Kanade (`goodFeaturesToTrack` + `calcOpticalFlowPyrLK`)
  y `cv2.estimateAffinePartial2D` con RANSAC.
- NO aplica deformaciones de perspectiva ni cizalle, preservando la geometría de
  los ángulos articulares en el plano sagital/frontal.
- RANSAC descarta automáticamente los puntos que se mueven junto con el paciente
  y retiene el movimiento rígido del fondo.
- Si existen pocos puntos confiables en un cuadro, recurre automáticamente a
  `cv2.phaseCorrelate` (traslación pura) como respaldo seguro.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from kinepose.config import StabilizationConfig
from kinepose.pipeline.acquisition import abrir_video, estimar_movimiento_camara
from kinepose.pipeline.video_io import transcodificar_h264


def _moving_average(curve: np.ndarray, radius: int) -> np.ndarray:
    """Suavizado con ventana móvil simétrica y padding por borde (sin desfase)."""
    if radius <= 0 or len(curve) < 3:
        return curve.copy()
    eff_radius = min(radius, max(1, (len(curve) - 1) // 2))
    window_size = 2 * eff_radius + 1
    kernel = np.ones(window_size, dtype=np.float64) / window_size
    padded = np.pad(curve, (eff_radius, eff_radius), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _smooth_trajectory(trajectory: np.ndarray, radius: int) -> np.ndarray:
    smoothed = np.copy(trajectory)
    for col in range(trajectory.shape[1]):
        smoothed[:, col] = _moving_average(trajectory[:, col], radius)
    return smoothed


def _background_mask(shape: tuple[int, int], exclude_center_pct: float) -> np.ndarray | None:
    """Crea una máscara que prioriza bordes/fondo excluyendo la banda central donde se mueve el paciente."""
    if exclude_center_pct <= 0.0 or exclude_center_pct >= 0.85:
        return None
    h, w = shape
    mask = np.full((h, w), 255, dtype=np.uint8)
    cw = int(w * exclude_center_pct)
    x0 = (w - cw) // 2
    y0 = int(h * 0.10)
    y1 = int(h * 0.92)
    mask[y0:y1, x0 : x0 + cw] = 0
    return mask


def _estimate_frame_transform(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    cfg: StabilizationConfig,
    bg_mask: np.ndarray | None = None,
) -> tuple[float, float, float]:
    """Estima (dx, dy, da) entre dos cuadros consecutivos priorizando puntos del fondo."""
    prev_pts = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=cfg.max_corners,
        qualityLevel=cfg.quality_level,
        minDistance=cfg.min_distance,
        mask=bg_mask,
        blockSize=3,
    )
    if prev_pts is None or len(prev_pts) < 12:
        prev_pts = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=cfg.max_corners,
            qualityLevel=cfg.quality_level,
            minDistance=cfg.min_distance,
            blockSize=3,
        )
    if prev_pts is not None and len(prev_pts) >= 12:
        curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None)
        if curr_pts is not None and status is not None:
            valid = status.ravel() == 1
            p0 = prev_pts[valid]
            p1 = curr_pts[valid]
            if len(p0) >= 8:
                matrix, _ = cv2.estimateAffinePartial2D(
                    p0,
                    p1,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=cfg.ransac_reproj_threshold,
                )
                if matrix is not None:
                    dx = float(matrix[0, 2])
                    dy = float(matrix[1, 2])
                    da = float(np.arctan2(matrix[1, 0], matrix[0, 0]))
                    return dx, dy, da

    # Respaldo seguro: correlación de fase (traslación pura)
    win = cv2.createHanningWindow(prev_gray.shape[::-1], cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(np.float32(prev_gray), np.float32(curr_gray), win)
    return float(dx), float(dy), 0.0


def _apply_safe_border_zoom(frame: np.ndarray, crop_pct: float) -> np.ndarray:
    """Aplica un zoom centrado mínimo para ocultar artefactos de borde tras warpAffine."""
    if crop_pct <= 0:
        return frame
    h, w = frame.shape[:2]
    scale = 1.0 + 2.0 * crop_pct
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0.0, scale)
    return cv2.warpAffine(frame, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def estabilizar_video(
    input_path: str | Path,
    output_path: str | Path,
    cfg: StabilizationConfig | None = None,
    mode: str = "auto",
    progress_cb: Callable[[int], None] | None = None,
) -> dict:
    """Estabiliza un video 2D y devuelve métricas diagnósticas antes/después.

    Parámetros:
        input_path: ruta al video original.
        output_path: ruta donde escribir el video estabilizado (.mp4).
        cfg: parámetros de estabilización (`StabilizationConfig`).
        mode: "auto" (solo estabiliza si p95 >= umbral), "always", o "off".
        progress_cb: callback opcional que recibe porcentaje entero (0..100).
    """
    cfg = cfg or StabilizationConfig()
    t0 = time.perf_counter()
    in_path = Path(input_path)
    out_path = Path(output_path)

    motion_before = estimar_movimiento_camara(in_path)
    p95_before = float(motion_before["desp_p95_pct"])

    if mode == "off" or (mode == "auto" and p95_before < cfg.auto_threshold_p95_pct):
        return {
            "applied": False,
            "mode": mode,
            "desp_p95_before_pct": p95_before,
            "desp_p95_after_pct": p95_before,
            "reduction_pct": 0.0,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "output_video_path": str(in_path),
        }

    # --- Pasada 1: estimar transformaciones cuadro a cuadro ---
    cap = abrir_video(in_path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n_total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    ok, first = cap.read()
    if not ok or first is None:
        cap.release()
        raise ValueError(f"No se pudo leer el primer cuadro de {in_path}")

    scale_out = 1.0
    if cfg.max_width_process and first.shape[1] > cfg.max_width_process:
        scale_out = cfg.max_width_process / first.shape[1]
        first = cv2.resize(first, None, fx=scale_out, fy=scale_out, interpolation=cv2.INTER_AREA)

    out_h, out_w = first.shape[:2]
    prev_gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    bg_mask = _background_mask((out_h, out_w), cfg.exclude_center_pct)
    transforms: list[tuple[float, float, float]] = []

    idx = 1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if scale_out < 1.0:
            frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        transforms.append(_estimate_frame_transform(prev_gray, curr_gray, cfg, bg_mask=bg_mask))
        prev_gray = curr_gray
        idx += 1
        if progress_cb and idx % 10 == 0:
            progress_cb(min(50, int(idx / n_total * 50)))
    cap.release()

    if not transforms:
        return {
            "applied": False,
            "mode": mode,
            "desp_p95_before_pct": p95_before,
            "desp_p95_after_pct": p95_before,
            "reduction_pct": 0.0,
            "elapsed_s": round(time.perf_counter() - t0, 3),
            "output_video_path": str(in_path),
        }

    transforms_arr = np.asarray(transforms, dtype=np.float64)
    trajectory = np.cumsum(transforms_arr, axis=0)
    smoothed = _smooth_trajectory(trajectory, cfg.smoothing_radius)
    diff = smoothed - trajectory
    transforms_smooth = transforms_arr + diff

    # --- Pasada 2: aplicar compensación y escribir video estabilizado ---
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cap = abrir_video(in_path)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))

    frame_i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if scale_out < 1.0:
                frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)

            if frame_i < len(transforms_smooth):
                dx, dy, da = transforms_smooth[frame_i]
            else:
                dx, dy, da = 0.0, 0.0, 0.0

            cos_a = np.cos(da)
            sin_a = np.sin(da)
            mat = np.array([[cos_a, -sin_a, dx], [sin_a, cos_a, dy]], dtype=np.float64)
            stabilized = cv2.warpAffine(
                frame,
                mat,
                (out_w, out_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            stabilized = _apply_safe_border_zoom(stabilized, cfg.border_crop_pct)
            writer.write(stabilized)
            frame_i += 1
            if progress_cb and frame_i % 10 == 0:
                progress_cb(50 + min(45, int(frame_i / n_total * 45)))
    finally:
        cap.release()
        writer.release()

    transcodificar_h264(out_path)
    motion_after = estimar_movimiento_camara(out_path)
    p95_after = float(motion_after["desp_p95_pct"])
    reduction = ((p95_before - p95_after) / p95_before * 100.0) if p95_before > 1e-6 else 0.0

    if progress_cb:
        progress_cb(100)

    return {
        "applied": True,
        "mode": mode,
        "desp_p95_before_pct": round(p95_before, 4),
        "desp_p95_after_pct": round(p95_after, 4),
        "reduction_pct": round(reduction, 2),
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "output_video_path": str(out_path),
    }
