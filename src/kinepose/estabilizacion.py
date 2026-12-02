"""
KinePose · Estabilización 2D de cámara (Iteración 6, etapa entre M1 y M3).

Basado en el módulo de estabilización de la rama dev-hito-3 del equipo
(src/kinepose/pipeline/stabilization.py): flujo óptico de Lucas-Kanade sobre esquinas del FONDO,
transformación rígida parcial (dx, dy, rotación) con RANSAC y suavizado de la trayectoria.

Diferencias con esa versión (para que encaje con el motor validado):
- No re-codifica el video: calcula una matriz por cuadro analizado y la aplica en memoria antes de
  MediaPipe y al dibujar el video anotado. Así se conservan las marcas de tiempo reales de cada cuadro
  (videos de celular con fps variable), que la versión con VideoWriter perdía.
- Solo traslación + rotación + un zoom fijo para ocultar bordes: ninguna deformación de perspectiva.
  Los ángulos ENTRE segmentos no cambian con una transformación rígida; lo que sí mejora es la
  inclinación del tronco respecto de la vertical, la detección de saltos del cuerpo y el seguimiento
  de MediaPipe entre cuadros.
- Modo "auto" (por defecto): solo se activa si M1 midió una cámara movida (p95 >= umbral).
"""
from __future__ import annotations

import cv2
import numpy as np

from kinepose import m1_adquisicion as m1


def _media_movil(curva: np.ndarray, radio: int) -> np.ndarray:
    if radio <= 0 or len(curva) < 3:
        return curva.copy()
    r = min(radio, max(1, (len(curva) - 1) // 2))
    k = np.ones(2 * r + 1) / (2 * r + 1)
    return np.convolve(np.pad(curva, (r, r), mode="edge"), k, mode="valid")


def _mascara_fondo(h: int, w: int, excluir_centro: float = 0.36):
    """Prioriza esquinas del fondo: excluye la banda central donde suele estar la persona."""
    m = np.full((h, w), 255, np.uint8)
    cw = int(w * excluir_centro)
    x0 = (w - cw) // 2
    m[int(h * 0.10):int(h * 0.92), x0:x0 + cw] = 0
    return m


def _transformacion(prev_g, g, mascara):
    """(dx, dy, da) entre dos cuadros: LK + RANSAC; respaldo: correlación de fase (solo traslación)."""
    for msk in (mascara, None):
        p0 = cv2.goodFeaturesToTrack(prev_g, maxCorners=320, qualityLevel=0.01, minDistance=20, mask=msk, blockSize=3)
        if p0 is not None and len(p0) >= 12:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(prev_g, g, p0, None)
            if p1 is not None and st is not None:
                ok = st.ravel() == 1
                if ok.sum() >= 8:
                    M, _ = cv2.estimateAffinePartial2D(p0[ok], p1[ok], method=cv2.RANSAC, ransacReprojThreshold=1.8)
                    if M is not None:
                        return float(M[0, 2]), float(M[1, 2]), float(np.arctan2(M[1, 0], M[0, 0]))
    win = cv2.createHanningWindow(prev_g.shape[::-1], cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(np.float32(prev_g), np.float32(g), win)
    return float(dx), float(dy), 0.0


def calcular(ruta_video: str, paso: int, lado_mayor: int, radio_s: float = 1.2, recorte: float = 0.0,
             ancho_proceso: int = 640, max_segundos=None) -> dict:
    """Primera pasada: matriz 2x3 de corrección para cada cuadro analizado (clave = índice del cuadro).
    Las matrices están en coordenadas del cuadro tal como lo entrega m1.iterar_cuadros(paso, lado_mayor)."""
    indices, tms, trans = [], [], []
    prev_g = mascara = None
    esc = 1.0
    W = H = None
    for i, t_ms, rgb in m1.iterar_cuadros(ruta_video, paso, lado_mayor):
        if max_segundos and t_ms / 1000 > max_segundos:
            break
        if W is None:
            H, W = rgb.shape[:2]
            esc = min(1.0, ancho_proceso / W)
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if esc < 1:
            g = cv2.resize(g, None, fx=esc, fy=esc, interpolation=cv2.INTER_AREA)
        if mascara is None:
            mascara = _mascara_fondo(*g.shape[:2])
        if prev_g is None:
            trans.append((0.0, 0.0, 0.0))
        else:
            dx, dy, da = _transformacion(prev_g, g, mascara)
            trans.append((dx / esc, dy / esc, da))
        indices.append(i); tms.append(t_ms)
        prev_g = g
    if len(indices) < 3:
        return {"matrices": {}, "aplicada": False}
    t = np.asarray(trans)
    tray = np.cumsum(t, axis=0)
    dt = np.median(np.diff(tms)) / 1000 if len(tms) > 1 else 1 / 30
    radio = max(1, int(round(radio_s / max(dt, 1e-3))))
    suave = np.column_stack([_media_movil(tray[:, c], radio) for c in range(3)])
    corr = suave - tray                         # corrección acumulada por cuadro
    zoom = 1.0 + 2.0 * recorte
    cx, cy = W / 2.0, H / 2.0
    Z = cv2.getRotationMatrix2D((cx, cy), 0.0, zoom)
    Z3 = np.vstack([Z, [0, 0, 1]])
    matrices = {}
    for i, (dx, dy, da) in zip(indices, corr):
        c, s = np.cos(da), np.sin(da)
        M3 = np.array([[c, -s, dx], [s, c, dy], [0, 0, 1]])
        matrices[int(i)] = (Z3 @ M3)[:2]
    return {"matrices": matrices, "aplicada": True, "radio_cuadros": radio, "recorte_pct": recorte * 100,
            "rotacion_max_deg": float(np.degrees(np.max(np.abs(corr[:, 2])))),
            "traslacion_max_px": float(np.max(np.hypot(corr[:, 0], corr[:, 1])))}


def aplicar(rgb: np.ndarray, M) -> np.ndarray:
    if M is None:
        return rgb
    H, W = rgb.shape[:2]
    return cv2.warpAffine(rgb, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def medir_movimiento(ruta_video: str, paso: int, n_pares: int = 60, ancho: int = 320) -> float:
    """Muestreo rápido del movimiento de cámara: n pares de cuadros consecutivos (al mismo paso que el
    análisis) repartidos en todo el video; correlación de fase sobre gris reducido. Devuelve el p95 del
    desplazamiento en % del ancho (misma escala que la regla «Cámara fija» del protocolo)."""
    cap = cv2.VideoCapture(ruta_video)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    desp = []
    try:
        for ini in np.linspace(0, max(n - paso - 1, 0), n_pares).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(ini))
            ok1, a = cap.read()
            for _ in range(paso - 1):
                cap.grab()
            ok2, b = cap.read()
            if not (ok1 and ok2):
                continue
            ga, gb = (np.float32(cv2.cvtColor(cv2.resize(f, (ancho, int(f.shape[0] * ancho / f.shape[1]))),
                                              cv2.COLOR_BGR2GRAY)) for f in (a, b))
            (dx, dy), _ = cv2.phaseCorrelate(ga, gb, cv2.createHanningWindow(ga.shape[::-1], cv2.CV_32F))
            desp.append(np.hypot(dx, dy) / ancho * 100)
    finally:
        cap.release()
    return float(np.percentile(desp, 95)) if desp else float("nan")


def decidir(modo: str, p95_pct: float, umbral_pct: float) -> bool:
    """modo: 'auto' (si la cámara se movió), 'siempre' o 'no'."""
    if modo == "siempre":
        return True
    if modo == "no":
        return False
    return bool(np.isfinite(p95_pct) and p95_pct >= umbral_pct)
