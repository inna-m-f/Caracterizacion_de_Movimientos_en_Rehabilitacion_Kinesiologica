"""M4 — Seguimiento temporal, corrección de intercambios L/R, suavizado y repeticiones."""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, medfilt, savgol_filter

# Pares simétricos distales de miembro inferior (rodilla, tobillo, talón, pie).
# No incluimos caderas (23, 24) porque en vista sagital la pelvis es estable y
# permutar caderas introduce saltos artificiales en el ángulo de cadera.
_LOWER_LIMB_PAIRS: tuple[tuple[int, int], ...] = (
    (25, 26),  # knee
    (27, 28),  # ankle
    (29, 30),  # heel
    (31, 32),  # foot_index
)
_FOOT_PAIRS: tuple[tuple[int, int], ...] = (
    (27, 28),  # ankle
    (29, 30),  # heel
    (31, 32),  # foot_index
)
_DISTAL_LEFT = (25, 27, 29, 31)
_DISTAL_RIGHT = (26, 28, 30, 32)
_FOOT_LEFT = (27, 29, 31)
_FOOT_RIGHT = (28, 30, 32)
_CHAIN_WEIGHTS = np.array([0.25, 1.0, 1.0, 1.0], dtype=np.float64)


def _weighted_dist(a: np.ndarray, b: np.ndarray, weights: np.ndarray) -> float:
    d = np.linalg.norm(a - b, axis=1)
    return float(np.sum(d * weights) / np.sum(weights))


def corregir_intercambio_piernas(
    lm: np.ndarray,
    fps: float = 30.0,
    vis_min: float = 0.35,
    swap_ratio: float = 0.72,
    min_saving_px: float = 18.0,
    max_glitch_s: float = 0.45,
) -> tuple[np.ndarray, dict[str, int]]:
    """Corrige intercambios izquierda<->derecha y colapsos de tobillo/pie en miembro inferior.

    En vista sagital (especialmente ejercicios acostados como puente de glúteo a 1 pierna),
    las rodillas casi se superponen en 2D mientras un pie está apoyado y el otro elevado.
    MediaPipe suele cometer tres errores:
    1. Intercambio completo de pierna L<->R.
    2. Intercambio sólo distal (tobillo/talón/pie) manteniendo las rodillas fijas.
    3. Colapso temporal de ambos tobillos hacia el mismo pie (o punto medio), generando
       pulsos cuadrados de ~90° que contaminan el gráfico y el conteo de repeticiones.

    Esta función mantiene una referencia suavizada (EMA) de ambas cadenas distales que NO
    se actualiza durante colapsos transitorios, deshace swaps completos y distales, y
    enmascara la visibilidad del pie en colapsos/saltos imposibles para que el suavizado
    interpole limpiamente sin falsos picos.

    Devuelve (landmarks_corregidos, estadisticas_dict).
    """
    out = lm.copy()
    stats = {"swaps_pierna": 0, "swaps_pie": 0, "colapsos_filtrados": 0}
    n = len(out)
    if n < 2:
        return out, stats

    def _valid_chain(frame: np.ndarray, idxs: tuple[int, ...]) -> np.ndarray | None:
        pts = frame[list(idxs), :2]
        vis = frame[list(idxs), 3]
        if np.isnan(pts).any() or float(np.mean(vis)) < vis_min:
            return None
        return pts.astype(np.float64)

    # Estimar separación típica entre tobillos para inicializar en un cuadro bien separado
    ank_dists = []
    valid_both = np.zeros(n, dtype=bool)
    for t in range(n):
        cl = _valid_chain(out[t], _DISTAL_LEFT)
        cr = _valid_chain(out[t], _DISTAL_RIGHT)
        if cl is not None and cr is not None:
            valid_both[t] = True
            ank_dists.append(float(np.linalg.norm(cl[1] - cr[1])))

    if not ank_dists:
        return out, stats

    sep_p75 = float(np.percentile(ank_dists, 75))
    init_t: int | None = None
    for t in range(n):
        if not valid_both[t]:
            continue
        cl = _valid_chain(out[t], _DISTAL_LEFT)
        cr = _valid_chain(out[t], _DISTAL_RIGHT)
        assert cl is not None and cr is not None
        if sep_p75 < 45.0 or float(np.linalg.norm(cl[1] - cr[1])) >= 0.55 * sep_p75:
            init_t = t
            break

    if init_t is None:
        init_t = int(np.argmax(valid_both))

    init_ref_l = _valid_chain(out[init_t], _DISTAL_LEFT)
    init_ref_r = _valid_chain(out[init_t], _DISTAL_RIGHT)
    if init_ref_l is None or init_ref_r is None:
        return out, stats

    max_glitch_frames = max(5, int(round(max_glitch_s * max(fps, 1.0))))
    foot_weights = np.ones(3, dtype=np.float64)

    def _run_pass(indices: range, ref_l: np.ndarray, ref_r: np.ndarray) -> None:
        consec = 0
        for t in indices:
            cur_l = _valid_chain(out[t], _DISTAL_LEFT)
            cur_r = _valid_chain(out[t], _DISTAL_RIGHT)
            ref_sep = float(np.linalg.norm(ref_l[1] - ref_r[1]))

            # Caso de un solo lado visible que saltó al pie opuesto
            if (cur_l is None) != (cur_r is None):
                if ref_sep >= 45.0:
                    if cur_l is not None:
                        d_own = float(np.linalg.norm(cur_l[1] - ref_l[1]))
                        d_opp = float(np.linalg.norm(cur_l[1] - ref_r[1]))
                        if d_opp < d_own * 0.65 and d_own > max(35.0, 0.32 * ref_sep):
                            out[t, list(_FOOT_LEFT), 3] = 0.0
                            stats["colapsos_filtrados"] += 1
                    elif cur_r is not None:
                        d_own = float(np.linalg.norm(cur_r[1] - ref_r[1]))
                        d_opp = float(np.linalg.norm(cur_r[1] - ref_l[1]))
                        if d_opp < d_own * 0.65 and d_own > max(35.0, 0.32 * ref_sep):
                            out[t, list(_FOOT_RIGHT), 3] = 0.0
                            stats["colapsos_filtrados"] += 1
                continue

            if cur_l is None or cur_r is None:
                continue

            # 1) Swap completo de pierna (ponderado en tobillo/pie)
            cost_keep = _weighted_dist(cur_l, ref_l, _CHAIN_WEIGHTS) + _weighted_dist(cur_r, ref_r, _CHAIN_WEIGHTS)
            cost_swap = _weighted_dist(cur_r, ref_l, _CHAIN_WEIGHTS) + _weighted_dist(cur_l, ref_r, _CHAIN_WEIGHTS)
            if cost_swap < cost_keep * swap_ratio and (cost_keep - cost_swap) >= min_saving_px:
                for li, ri in _LOWER_LIMB_PAIRS:
                    tmp = out[t, li].copy()
                    out[t, li] = out[t, ri]
                    out[t, ri] = tmp
                cur_l, cur_r = cur_r, cur_l
                stats["swaps_pierna"] += 1
            else:
                # 2) Swap sólo distal (tobillo/talón/pie) cuando rodillas están superpuestas
                f_keep = _weighted_dist(cur_l[1:], ref_l[1:], foot_weights) + _weighted_dist(
                    cur_r[1:], ref_r[1:], foot_weights
                )
                f_swap = _weighted_dist(cur_r[1:], ref_l[1:], foot_weights) + _weighted_dist(
                    cur_l[1:], ref_r[1:], foot_weights
                )
                if f_swap < f_keep * swap_ratio and (f_keep - f_swap) >= min_saving_px:
                    for li, ri in _FOOT_PAIRS:
                        tmp = out[t, li].copy()
                        out[t, li] = out[t, ri]
                        out[t, ri] = tmp
                    tmp_f = cur_l[1:].copy()
                    cur_l[1:] = cur_r[1:]
                    cur_r[1:] = tmp_f
                    stats["swaps_pie"] += 1

            # 3) Detección de colapso de ambos tobillos o salto teletransportado
            cur_sep = float(np.linalg.norm(cur_l[1] - cur_r[1]))
            d_l = float(np.linalg.norm(cur_l[1] - ref_l[1]))
            d_r = float(np.linalg.norm(cur_r[1] - ref_r[1]))
            jump_thresh = max(35.0, 0.32 * ref_sep)
            is_collapse = ref_sep >= 45.0 and (cur_sep < 0.45 * ref_sep or d_l > jump_thresh or d_r > jump_thresh)

            if is_collapse and consec < max_glitch_frames:
                consec += 1
                masked = False
                if d_l > jump_thresh or (cur_sep < 0.45 * ref_sep and d_l > 0.20 * ref_sep):
                    out[t, list(_FOOT_LEFT), 3] = 0.0
                    masked = True
                if d_r > jump_thresh or (cur_sep < 0.45 * ref_sep and d_r > 0.20 * ref_sep):
                    out[t, list(_FOOT_RIGHT), 3] = 0.0
                    masked = True
                if masked:
                    stats["colapsos_filtrados"] += 1
                # No actualizar ref_l/ref_r durante el colapso
                continue

            if consec >= max_glitch_frames:
                # El cambio persistió: el paciente realmente cambió de postura
                ref_l = cur_l.copy()
                ref_r = cur_r.copy()
            else:
                ref_l = 0.65 * ref_l + 0.35 * cur_l
                ref_r = 0.65 * ref_r + 0.35 * cur_r
            consec = 0

    _run_pass(range(init_t + 1, n), init_ref_l.copy(), init_ref_r.copy())
    if init_t > 0:
        _run_pass(range(init_t - 1, -1, -1), init_ref_l.copy(), init_ref_r.copy())

    return out, stats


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
