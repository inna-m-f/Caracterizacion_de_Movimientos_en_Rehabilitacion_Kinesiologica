"""M1 — Adquisición, validación de protocolo y diagnóstico de captura de video.

Responsabilidades:
- Abrir y validar contenedores de video (.mp4, .avi, .mov) respetando rotación móvil.
- Verificar condiciones medibles del protocolo clínico (RF1: FPS, resolución, duración).
- Estimar movimiento global de cámara mediante correlación de fase (FFT) para
  decidir automáticamente si el video requiere estabilización.
"""
from __future__ import annotations

import os
from collections.abc import Generator
from pathlib import Path

import cv2
import numpy as np

from kinepose.config import ProtocolConfig, VALID_VIDEO_EXTENSIONS

DEFAULT_PROTOCOL = ProtocolConfig()


def abrir_video(ruta: str | Path) -> cv2.VideoCapture:
    """Abre un VideoCapture con corrección automática de orientación móvil."""
    cap = cv2.VideoCapture(str(ruta))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return cap


def cargar_video(filepath: str | Path) -> dict:
    """Abre el video, valida formato y devuelve sus metadatos básicos."""
    path_str = str(filepath)
    ext = os.path.splitext(path_str)[1].lower()
    if ext not in VALID_VIDEO_EXTENSIONS:
        raise ValueError(f"Formato no soportado: {ext}. Use {sorted(VALID_VIDEO_EXTENSIONS)}")
    if not os.path.exists(path_str):
        raise ValueError(f"No existe el archivo: {path_str}")

    cap = abrir_video(path_str)
    if not cap.isOpened():
        raise ValueError("OpenCV no pudo abrir el video (códec no soportado o archivo dañado).")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, first_frame = cap.read()
    cap.release()
    if not ok or first_frame is None:
        raise ValueError("El video no tiene cuadros legibles.")

    height, width = first_frame.shape[:2]
    return {
        "ruta": path_str,
        "fps": fps,
        "ancho": int(width),
        "alto": int(height),
        "n_cuadros": n_frames,
        "duracion_s": float(n_frames / fps) if fps > 0 else 0.0,
        "orientacion": "vertical" if height > width else "horizontal",
    }


def verificar_protocolo_captura(
    info: dict,
    protocolo: ProtocolConfig | dict = DEFAULT_PROTOCOL,
) -> dict:
    """Evalúa las condiciones objetivas del protocolo de captura clínica."""
    if isinstance(protocolo, dict):
        fps_obj = float(protocolo.get("fps_objetivo", DEFAULT_PROTOCOL.fps_objetivo))
        fps_tol = float(protocolo.get("fps_tolerancia", DEFAULT_PROTOCOL.fps_tolerancia))
        wmin, hmin = protocolo.get(
            "resolucion_min",
            (DEFAULT_PROTOCOL.resolucion_min_ancho, DEFAULT_PROTOCOL.resolucion_min_alto),
        )
        dur_min = float(protocolo.get("duracion_min_s", DEFAULT_PROTOCOL.duracion_min_s))
    else:
        fps_obj = protocolo.fps_objetivo
        fps_tol = protocolo.fps_tolerancia
        wmin, hmin = protocolo.resolucion_min_ancho, protocolo.resolucion_min_alto
        dur_min = protocolo.duracion_min_s

    lado_largo = max(info["ancho"], info["alto"])
    lado_corto = min(info["ancho"], info["alto"])
    chequeos = {
        "fps_ok": abs(info["fps"] - fps_obj) <= fps_tol,
        "resolucion_ok": lado_largo >= wmin and lado_corto >= hmin,
        "duracion_ok": info["duracion_s"] >= dur_min,
    }
    chequeos["protocolo_ok"] = all(chequeos.values())
    return chequeos


def extraer_cuadros_rgb(
    filepath: str | Path,
    paso: int = 1,
    max_cuadros: int | None = None,
    ancho_max: int | None = None,
) -> Generator[tuple[int, np.ndarray], None, None]:
    """Generador de tuplas (indice, cuadro_rgb) con muestreo y reescalado opcionales."""
    cap = abrir_video(filepath)
    idx = 0
    entregados = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % paso == 0:
                if ancho_max and frame.shape[1] > ancho_max:
                    escala = ancho_max / frame.shape[1]
                    frame = cv2.resize(frame, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
                yield idx, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                entregados += 1
                if max_cuadros and entregados >= max_cuadros:
                    break
            idx += 1
    finally:
        cap.release()


def leer_cuadro(filepath: str | Path, indice: int = 0) -> np.ndarray:
    """Lee un único cuadro RGB por índice."""
    cap = abrir_video(filepath)
    cap.set(cv2.CAP_PROP_POS_FRAMES, indice)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise ValueError(f"No se pudo leer el cuadro {indice}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def estimar_movimiento_camara(
    filepath: str | Path,
    paso: int = 3,
    ancho: int = 360,
    umbral_fija_pct: float = DEFAULT_PROTOCOL.desplazamiento_camara_max_p95_pct,
) -> dict:
    """Estima el desplazamiento global entre cuadros mediante correlación de fase (FFT)."""
    cap = abrir_video(filepath)
    prev = None
    desp: list[float] = []
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % paso == 0:
                alto = max(16, int(frame.shape[0] * ancho / frame.shape[1]))
                gray = cv2.cvtColor(cv2.resize(frame, (ancho, alto)), cv2.COLOR_BGR2GRAY)
                gray_f = np.float32(gray)
                if prev is not None:
                    win = cv2.createHanningWindow(gray_f.shape[::-1], cv2.CV_32F)
                    (dx, dy), _ = cv2.phaseCorrelate(prev, gray_f, win)
                    desp.append(float(np.hypot(dx, dy) / ancho * 100.0))
                prev = gray_f
            idx += 1
    finally:
        cap.release()

    if not desp:
        return {"desp_medio_pct": 0.0, "desp_p95_pct": 0.0, "camara_fija": True}

    arr = np.asarray(desp, dtype=np.float64)
    p95 = float(np.percentile(arr, 95))
    return {
        "desp_medio_pct": float(arr.mean()),
        "desp_p95_pct": p95,
        "camara_fija": bool(p95 < umbral_fija_pct),
    }


def medir_calidad_imagen(frame_rgb: np.ndarray) -> dict:
    """Calcula nitidez (varianza del Laplaciano) y métricas de exposición."""
    gray = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    return {
        "nitidez": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "brillo_medio": float(gray.mean()),
        "saturados_pct": float(np.mean((gray > 250) | (gray < 5)) * 100.0),
    }
