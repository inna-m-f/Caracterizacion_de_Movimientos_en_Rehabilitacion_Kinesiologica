"""M2 — Preprocesamiento y segmentación PDI clásica (KinePose).

Implementa el flujo PDI clásico previo a Deep Learning:
RGB -> escala de grises (CLAHE opcional) -> suavizado gaussiano -> binarización
(Otsu automático o umbral explícito) -> apertura/cierre morfológico -> componente
conexa principal -> bounding box ROI + métricas de calidad PDI.

Incluye además `SegmentadorFondo` (sustracción de fondo con MOG2 o mediana) para
videos reales grabados en entornos clínicos/domiciliarios con fondo complejo.
"""
from __future__ import annotations

import cv2
import numpy as np


def convertir_espacio_color(frame_rgb: np.ndarray, blur: int = 5, clahe: bool = False) -> np.ndarray:
    """Convierte RGB a escala de grises con CLAHE y suavizado gaussiano opcionales."""
    gris = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    if clahe:
        gris = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gris)
    if blur and blur > 1:
        k = blur | 1
        gris = cv2.GaussianBlur(gris, (k, k), 0)
    return gris


def aplicar_binarizacion(
    gris: np.ndarray,
    umbral: int | None = None,
    invertir: bool = True,
) -> tuple[np.ndarray, int]:
    """Genera máscara binaria 0/255 y devuelve el umbral efectivo (Otsu si umbral=None)."""
    tipo = cv2.THRESH_BINARY_INV if invertir else cv2.THRESH_BINARY
    if umbral is None:
        t, mask = cv2.threshold(gris, 0, 255, tipo | cv2.THRESH_OTSU)
    else:
        t, mask = cv2.threshold(gris, int(umbral), 255, tipo)
    return mask, int(t)


def _kernel(tam: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tam, tam))


def filtrar_ruido_morfologico(
    mask: np.ndarray,
    k_apertura: int = 5,
    k_cierre: int = 15,
) -> np.ndarray:
    """Apertura elimina ruido aislado; cierre rellena huecos internos de la silueta."""
    out = mask
    if k_apertura:
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, _kernel(k_apertura))
    if k_cierre:
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, _kernel(k_cierre))
    return out


def componente_principal(mask: np.ndarray, area_min_frac: float = 0.005) -> np.ndarray:
    """Conserva únicamente la componente conexa de mayor área (sujeto único)."""
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return np.zeros_like(mask)
    areas = stats[1:, cv2.CC_STAT_AREA]
    idx = 1 + int(np.argmax(areas))
    if stats[idx, cv2.CC_STAT_AREA] < area_min_frac * mask.size:
        return np.zeros_like(mask)
    return np.where(etiquetas == idx, 255, 0).astype(np.uint8)


def rellenar_huecos(mask: np.ndarray) -> np.ndarray:
    """Rellena huecos internos mediante contornos externos."""
    contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    cv2.drawContours(out, contornos, -1, 255, thickness=cv2.FILLED)
    return out


def obtener_roi_sujeto(mask: np.ndarray, margen: float = 0.0) -> tuple[int, int, int, int] | None:
    """Calcula el bounding box (x, y, w, h) de la máscara con margen relativo opcional."""
    pts = cv2.findNonZero(mask)
    if pts is None:
        return None
    x, y, w, h = cv2.boundingRect(pts)
    if margen:
        height, width = mask.shape[:2]
        dx, dy = int(w * margen), int(h * margen)
        x0, y0 = max(0, x - dx), max(0, y - dy)
        x1, y1 = min(width, x + w + dx), min(height, y + h + dy)
        x, y, w, h = x0, y0, x1 - x0, y1 - y0
    return (int(x), int(y), int(w), int(h))


def metricas_segmentacion(
    mask_cruda: np.ndarray,
    mask_final: np.ndarray,
    bbox: tuple[int, int, int, int] | None = None,
) -> dict:
    """Calcula métricas PDI de área ocupada, ruido de fondo y encuadre."""
    total = mask_final.size
    area = int(np.count_nonzero(mask_final))
    ruido = int(np.count_nonzero((mask_cruda > 0) & (mask_final == 0)))
    metrics: dict = {
        "area_sujeto_pct": 100.0 * area / total,
        "ruido_fondo_px": ruido,
        "ruido_fondo_pct": 100.0 * ruido / total,
        "roi_detectada": bbox is not None,
    }
    if bbox is not None:
        height, width = mask_final.shape[:2]
        x, y, w, h = bbox
        metrics["toca_borde"] = x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1
        metrics["alto_roi_pct"] = 100.0 * h / height
    return metrics


def iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Intersection over Union entre dos máscaras binarias."""
    a, b = mask_a > 0, mask_b > 0
    union = np.count_nonzero(a | b)
    return float(np.count_nonzero(a & b) / union) if union else 0.0


def segmentar_sujeto(
    frame_rgb: np.ndarray,
    umbral: int | None = None,
    usar_morfologia: bool = True,
    invertir: bool = True,
    k_apertura: int = 5,
    k_cierre: int = 15,
    blur: int = 5,
    clahe: bool = False,
    margen_roi: float = 0.05,
    devolver_detalle: bool = False,
):
    """Segmenta al sujeto de un cuadro RGB mediante umbralización + morfología."""
    gris = convertir_espacio_color(frame_rgb, blur=blur, clahe=clahe)
    mask_cruda, umbral_usado = aplicar_binarizacion(gris, umbral=umbral, invertir=invertir)
    mask = filtrar_ruido_morfologico(mask_cruda, k_apertura, k_cierre) if usar_morfologia else mask_cruda.copy()
    mask = componente_principal(mask)
    if usar_morfologia:
        mask = rellenar_huecos(mask)
    bbox = obtener_roi_sujeto(mask, margen=margen_roi)
    if devolver_detalle:
        det = metricas_segmentacion(mask_cruda, mask, bbox)
        det["umbral_usado"] = umbral_usado
        return mask, bbox, det
    return mask, bbox


def modelo_fondo_mediana(cuadros_rgb: list[np.ndarray]) -> np.ndarray:
    """Estima el fondo estático mediante mediana temporal por píxel."""
    return np.median(np.stack(cuadros_rgb, axis=0), axis=0).astype(np.uint8)


class SegmentadorFondo:
    """Segmentación por sustracción de fondo (MOG2 o mediana estática)."""

    def __init__(
        self,
        metodo: str = "mog2",
        fondo_rgb: np.ndarray | None = None,
        umbral_dif: int = 25,
        k_apertura: int = 5,
        k_cierre: int = 21,
        margen_roi: float = 0.08,
    ) -> None:
        self.metodo = metodo
        self.umbral_dif = umbral_dif
        self.k_apertura = k_apertura
        self.k_cierre = k_cierre
        self.margen_roi = margen_roi
        self._fondo = cv2.cvtColor(fondo_rgb, cv2.COLOR_RGB2LAB) if fondo_rgb is not None else None
        self._mog2 = (
            cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=True)
            if metodo == "mog2"
            else None
        )

    def aplicar(self, frame_rgb: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int] | None, dict]:
        if self.metodo == "mediana" and self._fondo is not None:
            lab = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2LAB)
            dif = np.linalg.norm(lab.astype(np.float32) - self._fondo.astype(np.float32), axis=2)
            mask_cruda = (dif > self.umbral_dif).astype(np.uint8) * 255
        else:
            raw = self._mog2.apply(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
            mask_cruda = np.where(raw == 255, 255, 0).astype(np.uint8)

        mask = filtrar_ruido_morfologico(mask_cruda, self.k_apertura, self.k_cierre)
        mask = rellenar_huecos(componente_principal(mask))
        bbox = obtener_roi_sujeto(mask, margen=self.margen_roi)
        return mask, bbox, metricas_segmentacion(mask_cruda, mask, bbox)
