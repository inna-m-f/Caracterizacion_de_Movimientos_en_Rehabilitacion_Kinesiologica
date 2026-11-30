"""M4 — Seguimiento temporal, suavizado de trayectorias y segmentación de repeticiones."""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, medfilt, savgol_filter


def suavizar_senales_temporales(
    serie: np.ndarray,
    fps: float = 30.0,
    ventana_s: float = 0.33,
    orden: int = 2,
    hueco_max_s: float = 0.5,
) -> np.ndarray:
    """Interpola huecos cortos, filtra outliers (mediana) y aplica Savitzky-Golay."""
    s = np.asarray(serie, dtype=np.float64).copy()
    n = len(s)
    ok = ~np.isnan(s)
    if ok.sum() < 5:
        return s

    t = np.arange(n)
    interp = np.interp(t, t[ok], s[ok])

    hueco_max = int(hueco_max_s * fps)
    run = 0
    largos = np.zeros(n, dtype=bool)
    for i in range(n + 1):
        if i < n and not ok[i]:
            run += 1
        else:
            if run > hueco_max:
                largos[i - run : i] = True
            run = 0

    med_k = min(7, n if n % 2 == 1 else max(1, n - 1))
    win = max(5, int(ventana_s * fps) | 1)
    max_win = n if n % 2 == 1 else n - 1
    win = min(win, max_win)
    if win <= orden:
        out = medfilt(interp, med_k) if med_k >= 3 else interp
    else:
        out = savgol_filter(medfilt(interp, med_k) if med_k >= 3 else interp, win, orden)

    out[largos] = np.nan
    out[: int(np.argmax(ok))] = np.nan
    tail = int(np.argmax(ok[::-1]))
    if tail > 0:
        out[n - tail :] = np.nan
    return out


def suavizar_trayectorias_ema(serie: np.ndarray, alpha: float = 0.3) -> np.ndarray:
    """Filtro de media móvil exponencial (EMA) respetando valores NaN."""
    s = np.asarray(serie, dtype=np.float64)
    out = np.full_like(s, np.nan)
    prev = np.nan
    for i, val in enumerate(s):
        if np.isnan(val):
            continue
        prev = val if np.isnan(prev) else alpha * val + (1.0 - alpha) * prev
        out[i] = prev
    return out


def medir_jitter_angular(serie: np.ndarray) -> float:
    """Cuantifica el jitter de alta frecuencia como la desv. estándar de la 2da diferencia (°)."""
    s = np.asarray(serie, dtype=np.float64)
    ok = ~np.isnan(s)
    if ok.sum() < 6:
        return 0.0
    interp = np.interp(np.arange(len(s)), np.flatnonzero(ok), s[ok])
    diff2 = np.diff(interp, n=2)
    return float(np.std(diff2))


def detectar_repeticiones(
    serie: np.ndarray,
    fps: float,
    tipo: str = "valle",
    prominencia: float = 10.0,
    dist_min_s: float = 1.0,
    dur_min_s: float = 1.5,
) -> list[dict]:
    """Segmenta el ejercicio en repeticiones individuales a partir de la curva suavizada."""
    s = np.asarray(serie, dtype=np.float64)
    ok = ~np.isnan(s)
    if ok.sum() < 10:
        return []

    x = np.interp(np.arange(len(s)), np.flatnonzero(ok), s[ok])
    sig = -x if tipo == "valle" else x
    picos, _ = find_peaks(sig, prominence=prominencia, distance=max(1, int(dist_min_s * fps)))
    reps: list[dict] = []

    for k, p in enumerate(picos):
        ini = int(picos[k - 1]) if k > 0 else 0
        fin = int(picos[k + 1]) if k + 1 < len(picos) else len(s) - 1
        a = ini + int(np.argmax(-sig[ini:p])) if p > ini else ini
        b = int(p) + int(np.argmax(-sig[p : fin + 1]))
        seg = s[a : b + 1]
        bajada = abs(x[a] - x[p])
        subida = abs(x[b] - x[p])
        dur = (b - a) / fps
        if dur >= dur_min_s:
            reps.append(
                {
                    "inicio": int(a),
                    "pico": int(p),
                    "fin": int(b),
                    "angulo_pico": float(x[p]),
                    "rom": float(np.nanmax(seg) - np.nanmin(seg)),
                    "duracion_s": float(dur),
                    "completa": bool(subida >= 0.6 * bajada and bajada >= 0.6 * subida),
                }
            )
    return reps
