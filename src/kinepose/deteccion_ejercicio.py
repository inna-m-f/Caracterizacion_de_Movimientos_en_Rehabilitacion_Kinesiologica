"""
KinePose · Detección automática del ejercicio (Iteración 6).

Adaptado del clasificador biomecánico de la rama dev-hito-3 (src/kinepose/pipeline/exercise_classifier.py):
reglas interpretables sobre la cinemática real del video, sin aprendizaje automático ni nombres de archivo.
  1. Postura: de pie o acostado (orientación del tronco hombro→cadera en la imagen).
  2. Plano: frontal o lateral (ancho aparente de hombros / largo del tronco).
  3. Rango de cada articulación (percentil 95 − percentil 5 de la serie validada y suavizada por M4).
  4. Articulación dominante → ejercicio del catálogo con esa articulación principal, postura y plano.

Es una SUGERENCIA: la sesión queda marcada «detectado automáticamente» hasta que el kinesiólogo la confirma
o elige otro ejercicio. Nunca reemplaza la decisión clínica.
"""
from __future__ import annotations

import numpy as np

from kinepose import config_kinepose as CFG

TODAS = ("rodilla", "cadera", "hombro", "codo", "tronco")
EJ_TODAS = {"nombre": "Detección", "vista": "frontal", "posicion": "de_pie", "lateralidad": "lado_visible",
            "angulos": list(TODAS), "principal": "rodilla", "segmentos": []}


def _rom(serie) -> float:
    v = np.asarray(serie, float)
    v = v[np.isfinite(v)]
    if len(v) < 5:
        return 0.0
    return float(np.percentile(v, 95) - np.percentile(v, 5))


def _postura_y_plano(lm: np.ndarray, valid: np.ndarray) -> tuple[str, str, float]:
    ok = valid[:, [11, 12, 23, 24]].any(axis=1)
    if not ok.any():
        return "de_pie", "lateral", float("nan")
    hom = np.nanmean(lm[:, [11, 12], :2], axis=1)
    cad = np.nanmean(lm[:, [23, 24], :2], axis=1)
    dv = (cad - hom)[ok]
    dx, dy = np.nanmedian(np.abs(dv[:, 0])), np.nanmedian(np.abs(dv[:, 1]))
    postura = "decubito" if dx > dy * 1.15 else "de_pie"
    ancho = np.linalg.norm(lm[:, 11, :2] - lm[:, 12, :2], axis=1)[ok]
    tronco = np.linalg.norm(cad - hom, axis=1)[ok]
    razon = float(np.nanmedian(ancho) / (np.nanmedian(tronco) + 1e-6))
    plano = "frontal" if razon > CFG.PARAMETROS["razon_hombros_tronco_frontal"] else "lateral"
    return postura, plano, razon


def detectar(an: dict, lm: np.ndarray) -> dict:
    """`an` = resultado de pipeline.analizar_series(lm, …, EJ_TODAS, …)."""
    roms = {j: round(_rom(an["emas"].get(j, [])), 1) for j in TODAS}
    postura, plano, razon = _postura_y_plano(lm, an["valid"])
    dom = max(roms, key=roms.get)
    orden = sorted(roms.values(), reverse=True)
    margen = orden[0] - orden[1]
    patron = None
    if roms[dom] < 12:
        principal, conf = dom, 35
        razon_txt = f"Amplitud baja en todas las articulaciones (máximo {dom}: {roms[dom]:.0f}°): revisar."
    elif roms["rodilla"] >= 28 and roms["cadera"] >= 20 and postura == "de_pie":
        principal, conf, patron = "rodilla", min(96, int(68 + min(28, roms["rodilla"] * 0.25))), "sentadilla"
        razon_txt = (f"Rodilla ({roms['rodilla']:.0f}°) y cadera ({roms['cadera']:.0f}°) se mueven juntas "
                     f"de pie: patrón de sentadilla.")
    else:
        principal = dom
        conf = min(94 if dom != "tronco" else 90, int((62 if dom != "tronco" else 58) + min(30, margen * 0.6)))
        razon_txt = (f"Mayor rango en {CFG.DEF_ANGULOS[dom]['nombre'].lower()} ({roms[dom]:.0f}°), "
                     f"{'acostado' if postura == 'decubito' else 'de pie'}, vista {plano}.")
    return {"principal": principal, "patron": patron, "postura": postura, "plano": plano, "razon_hombros_tronco": razon,
            "confianza_pct": int(conf), "rangos_deg": roms, "explicacion": razon_txt}
