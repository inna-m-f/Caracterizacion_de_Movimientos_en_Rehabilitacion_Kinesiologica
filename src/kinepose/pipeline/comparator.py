"""M5 — Comparador visual, normalización temporal (Spline/DTW) y alertas clínicas inter-sesión."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from kinepose.pipeline.pose import LADO

ANGULOS_FLEXION = {"rodilla", "cadera", "codo"}
NOMBRES = {
    "rodilla": "Flexión de rodilla",
    "cadera": "Flexión de cadera",
    "tronco": "Inclinación del tronco",
    "hombro": "Elevación de hombro",
    "codo": "Flexión de codo",
    "muslo": "Inclinación del muslo",
    "pierna": "Inclinación de la pierna",
}


def cargar_sesion(prefijo: str | Path, etiqueta: str | None = None) -> dict:
    """Carga una sesión procesada (<prefijo>_series.npz + <prefijo>_reporte.json)."""
    pref = str(prefijo)
    d = np.load(pref + "_series.npz")
    with open(pref + "_reporte.json", encoding="utf-8") as fh:
        rep = json.load(fh)
    series = {k: d[k] for k in d.files if k not in ("landmarks", "fps", "crudo")}
    return {
        "etiqueta": etiqueta or os.path.basename(pref),
        "series": series,
        "landmarks": d["landmarks"],
        "fps": float(d["fps"]),
        "reps": rep["repeticiones"],
        "lado": rep["lado"],
        "principal": rep["angulo_principal"],
        "reporte": rep,
    }


def extraer_repeticion(sesion: dict, k: int) -> dict:
    """Extrae la k-ésima repetición (1-indexada) de una sesión."""
    r = sesion["reps"][k - 1]
    sl = slice(r["inicio"], r["fin"] + 1)
    return {
        "etiqueta": f"{sesion['etiqueta']} · R{k}",
        "series": {n: s[sl] for n, s in sesion["series"].items()},
        "landmarks": sesion["landmarks"][sl],
        "fps": sesion["fps"],
        "lado": sesion["lado"],
        "principal": sesion["principal"],
        "duracion_s": r["duracion_s"],
        "completa": r["completa"],
    }


def sesion_como_repeticion_unica(sesion: dict) -> dict:
    """Fallback cuando no se detectaron repeticiones completas: usa la secuencia entera."""
    n = len(sesion["landmarks"])
    return {
        "etiqueta": f"{sesion['etiqueta']} (completa)",
        "series": sesion["series"],
        "landmarks": sesion["landmarks"],
        "fps": sesion["fps"],
        "lado": sesion["lado"],
        "principal": sesion["principal"],
        "duracion_s": float(n / max(sesion["fps"], 1.0)),
        "completa": True,
    }


def normalizar_ciclo_movimiento(serie: np.ndarray, n: int = 101) -> np.ndarray:
    """Remuestrea la curva angular al 0..100 % del ciclo mediante spline cúbica."""
    s = np.asarray(serie, dtype=np.float64)
    ok = ~np.isnan(s)
    if ok.sum() < 4:
        return np.full(n, np.nan)
    t = np.linspace(0.0, 1.0, len(s))
    cs = CubicSpline(t[ok], s[ok])
    return cs(np.linspace(0.0, 1.0, n))


def curva_promedio(reps: list[dict], angulo: str, n: int = 101) -> tuple[np.ndarray, np.ndarray]:
    """Calcula media y desviación estándar de varias repeticiones normalizadas (0..100 %)."""
    mat = np.stack([normalizar_ciclo_movimiento(r["series"][angulo], n) for r in reps])
    return np.nanmean(mat, axis=0), np.nanstd(mat, axis=0)


def dtw(a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray]:
    """Dynamic Time Warping entre dos curvas 1D; devuelve diferencia media (°) y camino."""
    a = np.nan_to_num(np.asarray(a, dtype=np.float64), nan=0.0)
    b = np.nan_to_num(np.asarray(b, dtype=np.float64), nan=0.0)
    n, m = len(a), len(b)
    dp = np.full((n + 1, m + 1), np.inf)
    dp[0, 0] = 0.0
    cost = np.abs(a[:, None] - b[None, :])
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dp[i, j] = cost[i - 1, j - 1] + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])

    i, j, camino = n, m, []
    while i > 0 and j > 0:
        camino.append((i - 1, j - 1))
        step = int(np.argmin([dp[i - 1, j - 1], dp[i - 1, j], dp[i, j - 1]]))
        if step == 0:
            i, j = i - 1, j - 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    path = np.array(camino[::-1])
    return float(cost[path[:, 0], path[:, 1]].mean()), path


def a_clinico(angulo: str, valores: np.ndarray) -> np.ndarray:
    """Convierte ángulo interno de MediaPipe a convención goniométrica de flexión."""
    return 180.0 - valores if angulo in ANGULOS_FLEXION else valores


def metricas_repeticion(rep: dict, angulos: list[str]) -> dict:
    m: dict[str, float] = {"duracion_s": float(rep["duracion_s"])}
    for ang in angulos:
        v = a_clinico(ang, rep["series"][ang])
        if np.all(np.isnan(v)):
            m[f"{ang}_max"] = 0.0
            m[f"{ang}_rom"] = 0.0
        else:
            m[f"{ang}_max"] = float(np.nanmax(v))
            m[f"{ang}_rom"] = float(np.nanmax(v) - np.nanmin(v))
    return m


def metricas_promedio(reps: list[dict], angulos: list[str]) -> dict:
    ms = [metricas_repeticion(r, angulos) for r in reps]
    return {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}


def evaluar_desviaciones_clinicas(
    ref: dict,
    act: dict,
    umbral_pct: float = 10.0,
    dif_min_grados: float = 5.0,
    dif_min_s: float = 0.5,
) -> list[dict]:
    """Evalúa variación relativa Δ% y dispara alertas clínicas cuando |Δ%| > umbral."""
    filas: list[dict] = []
    for k in ref:
        r, a = float(ref[k]), float(act[k])
        dif = a - r
        pct = (dif / abs(r) * 100.0) if abs(r) > 1e-6 else 0.0
        es_tiempo = k == "duracion_s"
        dif_min = dif_min_s if es_tiempo else dif_min_grados
        alerta = abs(pct) > umbral_pct and abs(dif) >= dif_min
        if es_tiempo:
            nombre, unidad = "Duración de repetición", "s"
        else:
            base, suf = k.rsplit("_", 1)
            etiq = NOMBRES.get(base, base)
            nombre = f"{etiq} (máx.)" if suf == "max" else f"{etiq} (ROM)"
            unidad = "°"
        filas.append(
            {
                "clave": k,
                "nombre": nombre,
                "unidad": unidad,
                "ref": round(r, 2),
                "act": round(a, 2),
                "dif": round(dif, 2),
                "delta_pct": round(pct, 2),
                "alerta": bool(alerta),
            }
        )
    return filas


def generar_resumen_texto(
    filas: list[dict],
    etq_ref: str,
    etq_act: str,
    dtw_grados: dict[str, float] | None = None,
) -> str:
    """Genera un resumen clínico en lenguaje natural para el evaluador."""
    alertas = [f for f in filas if f["alerta"]]
    if not alertas:
        partes = [f"Entre '{etq_ref}' y '{etq_act}' no se detectaron desviaciones clínicas mayores al 10 %."]
    else:
        detalles = [
            f"{f['nombre']} {'aumentó' if f['dif'] > 0 else 'disminuyó'} "
            f"{abs(f['dif']):.1f}{f['unidad']} ({f['delta_pct']:+.1f} %)"
            for f in alertas
        ]
        partes = [f"Entre '{etq_ref}' y '{etq_act}' se detectaron {len(alertas)} cambio(s) relevantes: " + "; ".join(detalles) + "."]
    if dtw_grados:
        dtw_txt = ", ".join(f"{NOMBRES.get(k, k)}: {v:.1f}°" for k, v in dtw_grados.items())
        partes.append(f"Diferencia promedio de trayectoria (DTW): {dtw_txt}.")
    return " ".join(partes)


def extraer_esqueleto_normalizado(rep: dict, porcentajes: tuple[int, ...] = (0, 25, 50, 75, 100)) -> list[dict]:
    """Extrae la cadena articular normalizada en escala y posición para 5 instantes del ciclo."""
    lm = rep["landmarks"]
    lado = rep["lado"]
    idx = {k: int(v) for k, v in LADO[lado].items()}
    orden = ("hombro", "cadera", "rodilla", "tobillo", "pie")
    n = len(lm)

    # Largo de referencia = mediana de (muslo + tibia) para invariancia de escala
    muslo = np.linalg.norm(lm[:, idx["cadera"], :2] - lm[:, idx["rodilla"], :2], axis=1)
    tibia = np.linalg.norm(lm[:, idx["rodilla"], :2] - lm[:, idx["tobillo"], :2], axis=1)
    escala = float(np.nanmedian(muslo + tibia))
    if not np.isfinite(escala) or escala < 1e-3:
        escala = 100.0

    poses: list[dict] = []
    for pct in porcentajes:
        fi = min(n - 1, max(0, int(round(pct / 100.0 * (n - 1)))))
        cadera = lm[fi, idx["cadera"], :2]
        puntos: dict[str, list[float] | None] = {}
        for k in orden:
            pt = lm[fi, idx[k], :2]
            vis = float(lm[fi, idx[k], 3])
            if np.isnan(pt).any() or np.isnan(cadera).any() or vis < 0.3:
                puntos[k] = None
            else:
                norm = (pt - cadera) / escala
                puntos[k] = [round(float(norm[0]), 4), round(float(-norm[1]), 4)]
        poses.append({"pct": pct, "puntos": puntos})
    return poses


def superponer_esqueletos_2d(
    ax,
    rep_ref: dict,
    rep_act: dict,
    colores: tuple[str, str] = ("#0f766e", "#dc2626"),
) -> None:
    """Superpone esqueletos normalizados de dos repeticiones en 0-25-50-75-100 % en Matplotlib."""
    orden = ("hombro", "cadera", "rodilla", "tobillo", "pie")
    p_ref = extraer_esqueleto_normalizado(rep_ref)
    p_act = extraer_esqueleto_normalizado(rep_act)

    for slot, (pr, pa) in enumerate(zip(p_ref, p_act)):
        offset_x = slot * 1.45
        for pose, color, alpha in ((pr, colores[0], 0.9), (pa, colores[1], 0.85)):
            pts = pose["puntos"]
            coords = [pts[k] for k in orden if pts[k] is not None]
            if len(coords) >= 2:
                xs = [c[0] + offset_x for c in coords]
                ys = [c[1] for c in coords]
                ax.plot(xs, ys, "-o", color=color, lw=2.5, ms=4, alpha=alpha)
        ax.text(offset_x, -1.18, f"{pr['pct']} %", ha="center", va="top", fontsize=9, color="#475569")

    ax.set_aspect("equal")
    ax.axis("off")
