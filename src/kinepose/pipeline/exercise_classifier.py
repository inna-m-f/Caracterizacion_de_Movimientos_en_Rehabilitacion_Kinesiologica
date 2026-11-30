"""Clasificador biomecánico automático de ejercicios a partir de landmarks y ángulos 2D.

En lugar de depender de nombres de carpetas o exigir que el usuario clasifique
manualmente cada grabación antes de procesarla, este módulo analiza la firma
cinemática real del movimiento:
- Postura global (de pie vs. acostado/horizontal).
- Plano de observación estimado (sagital/lateral vs. frontal).
- Rango de movimiento (ROM) de cada articulación (rodilla, cadera, hombro, codo, tronco).
- Articulación dominante y grado de confianza explicable.
"""
from __future__ import annotations

import numpy as np

from kinepose.pipeline.comparator import a_clinico
from kinepose.pipeline.pose import LADO
from kinepose.pipeline.tracking import suavizar_senales_temporales

JOINT_CANDIDATES = ("rodilla", "cadera", "hombro", "codo", "tronco")


def _safe_rom(series: np.ndarray) -> float:
    valid = series[~np.isnan(series)]
    if len(valid) < 5:
        return 0.0
    # Percentiles 5 y 95 reducen la sensibilidad a un único outlier aislado
    return float(np.percentile(valid, 95) - np.percentile(valid, 5))


def _estimate_posture_and_plane(lm: np.ndarray, lado: str) -> tuple[str, str]:
    idx = {k: int(v) for k, v in LADO[lado].items()}
    sh = lm[:, idx["hombro"], :2]
    hip = lm[:, idx["cadera"], :2]
    dv = hip - sh
    dx = np.nanmedian(np.abs(dv[:, 0])) if not np.all(np.isnan(dv[:, 0])) else 0.0
    dy = np.nanmedian(np.abs(dv[:, 1])) if not np.all(np.isnan(dv[:, 1])) else 1.0
    posture = "acostado" if dx > dy * 1.15 else "de_pie"

    # Plano frontal vs sagital: razón entre ancho aparente de hombros y largo de tronco
    l_sh = lm[:, int(LADO["izq"]["hombro"]), :2]
    r_sh = lm[:, int(LADO["der"]["hombro"]), :2]
    sh_width = np.nanmedian(np.linalg.norm(l_sh - r_sh, axis=1))
    trunk_len = np.nanmedian(np.linalg.norm(dv, axis=1))
    ratio = float(sh_width / (trunk_len + 1e-6)) if np.isfinite(sh_width) and np.isfinite(trunk_len) else 0.0
    view_plane = "frontal" if ratio > 0.48 else "sagital"
    return posture, view_plane


def clasificar_ejercicio_automatico(
    lm: np.ndarray,
    angulos: dict[str, np.ndarray],
    fps: float,
    lado: str,
) -> dict:
    """Infiere el tipo de ejercicio y la articulación principal a partir de la cinemática."""
    roms: dict[str, float] = {}
    for j in JOINT_CANDIDATES:
        if j in angulos:
            sm = suavizar_senales_temporales(angulos[j], fps)
            roms[j] = round(_safe_rom(a_clinico(j, sm)), 2)
        else:
            roms[j] = 0.0

    posture, view_plane = _estimate_posture_and_plane(lm, lado)
    dominant = max(roms, key=lambda k: roms[k])
    dom_rom = roms[dominant]
    sorted_roms = sorted(roms.values(), reverse=True)
    margin = dom_rom - (sorted_roms[1] if len(sorted_roms) > 1 else 0.0)

    # Reglas biomecánicas interpretables (generalizables a cualquier paciente/video)
    if dom_rom < 12.0:
        ex_id = "sin_clasificar"
        ex_name = "Movimiento de baja amplitud (revisar)"
        primary = dominant
        reason = f"Amplitud angular baja en todas las articulaciones (máx. {dominant}: {dom_rom:.1f}°)."
        conf = 35
    elif roms["rodilla"] >= 28.0 and roms["cadera"] >= 20.0 and posture == "de_pie":
        ex_id = "sentadilla"
        ex_name = "Sentadilla / Flexión de rodilla"
        primary = "rodilla"
        reason = (
            f"Patrón combinado de rodilla ({roms['rodilla']:.0f}°) y cadera ({roms['cadera']:.0f}°) "
            f"en postura de pie ({view_plane})."
        )
        conf = min(96, int(68 + min(28, roms["rodilla"] * 0.25)))
    elif dominant == "rodilla":
        ex_id = "flexion_rodilla"
        ex_name = "Flexión / extensión de rodilla"
        primary = "rodilla"
        reason = f"Mayor rango de movimiento en rodilla ({roms['rodilla']:.0f}°) en posición {posture} ({view_plane})."
        conf = min(94, int(62 + min(30, margin * 0.6)))
    elif dominant == "cadera":
        ex_id = "flexion_cadera"
        ex_name = "Elevación / flexión de cadera"
        primary = "cadera"
        reason = f"Mayor rango de movimiento en cadera ({roms['cadera']:.0f}°) en posición {posture} ({view_plane})."
        conf = min(94, int(62 + min(30, margin * 0.6)))
    elif dominant == "hombro":
        ex_id = "elevacion_hombro"
        ex_name = "Elevación / abducción de hombro"
        primary = "hombro"
        reason = f"Mayor rango de movimiento en hombro ({roms['hombro']:.0f}°) en plano {view_plane}."
        conf = min(94, int(62 + min(30, margin * 0.6)))
    elif dominant == "codo":
        ex_id = "flexion_codo"
        ex_name = "Flexión / extensión de codo"
        primary = "codo"
        reason = f"Mayor rango de movimiento en codo ({roms['codo']:.0f}°) en plano {view_plane}."
        conf = min(94, int(62 + min(30, margin * 0.6)))
    else:
        ex_id = "inclinacion_tronco"
        ex_name = "Control / inclinación de tronco"
        primary = "tronco"
        reason = f"Mayor variación angular en tronco ({roms['tronco']:.0f}°) en plano {view_plane}."
        conf = min(90, int(58 + min(28, margin * 0.6)))

    return {
        "suggested_exercise_id": ex_id,
        "suggested_exercise_name": ex_name,
        "primary_angle": primary,
        "dominant_joint": dominant,
        "posture": posture,
        "view_plane": view_plane,
        "confidence_pct": conf,
        "roms_deg": roms,
        "reason": reason,
    }
