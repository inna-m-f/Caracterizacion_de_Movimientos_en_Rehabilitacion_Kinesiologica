from __future__ import annotations

import numpy as np
from typing import List

# ==========================================
# Módulo 4: Seguimiento Temporal (Tracking)
# ==========================================
class TrackerArticular:
    """
    Acumula secuencialmente los ángulos calculados en el Módulo 3 
    para construir la serie de tiempo completa de una ejecución.
    """
    def __init__(self):
        self.serie_angular = []

    def registrar_angulo(self, angulo: float):
        """Almacena el ángulo validando que no sea nulo."""
        if angulo is not None:
            self.serie_angular.append(angulo)

    def obtener_serie(self) -> List[float]:
        """Retorna la serie temporal completa de la sesión."""
        return self.serie_angular

# ==========================================
# [Iteración 1] Funciones de M4 según la sección 5.4 del Documento de Análisis y Diseño
# ==========================================
# Principio: los datos originales nunca se sobrescriben. Una medición no confiable queda como
# NaN (y con su bandera), en vez de convertirse en un número aparentemente válido.

def validar_confianza_articular(lm: np.ndarray, vis_min: float = 0.5, tam: tuple | None = None) -> np.ndarray:
    """(T,33) bool: punto detectado, con visibilidad >= vis_min y (si se da tam=(W,H)) dentro de la imagen."""
    ok = np.isfinite(lm[..., 0]) & (np.nan_to_num(lm[..., 3], nan=0.0) >= vis_min)
    if tam is not None:
        W, H = tam
        ok &= (lm[..., 0] >= 0) & (lm[..., 0] < W) & (lm[..., 1] >= 0) & (lm[..., 1] < H)
    return ok


def _runs(mask: np.ndarray):
    """Tramos consecutivos True de un arreglo booleano -> lista de (inicio, fin_inclusive)."""
    out, ini = [], None
    for i, v in enumerate(list(mask) + [False]):
        if v and ini is None:
            ini = i
        elif not v and ini is not None:
            out.append((ini, i - 1))
            ini = None
    return out


def largo_tronco(lm: np.ndarray, valid: np.ndarray) -> float:
    """Mediana de la distancia punto medio de hombros - punto medio de caderas (px): escala corporal."""
    ok = valid[:, [11, 12, 23, 24]].all(axis=1)
    if not ok.any():
        return float("nan")
    hom = lm[ok][:, [11, 12], :2].mean(axis=1)
    cad = lm[ok][:, [23, 24], :2].mean(axis=1)
    return float(np.median(np.linalg.norm(hom - cad, axis=1)))


def verificar_continuidad_temporal(lm: np.ndarray, valid: np.ndarray, t_s: np.ndarray,
                                   max_torsos_por_s: float = 7.5, hueco_min_s: float = 0.0) -> dict:
    """Detecta (a) pérdidas de seguimiento: cuadros sin persona detectada y (b) saltos: el centro
    del cuerpo se desplaza más rápido de lo físicamente plausible (típico cuando MediaPipe salta
    a otra persona del fondo o a un falso positivo). La velocidad se mide en largos de tronco/s,
    por lo que no depende de la distancia a la cámara."""
    T = len(lm)
    detectado = np.isfinite(lm[:, 0, 0])
    tronco = largo_tronco(lm, valid)
    centro = np.full((T, 2), np.nan)
    ok_c = valid[:, [23, 24]].all(axis=1)
    centro[ok_c] = lm[ok_c][:, [23, 24], :2].mean(axis=1)
    ok_h = ~ok_c & valid[:, [11, 12]].all(axis=1)
    centro[ok_h] = lm[ok_h][:, [11, 12], :2].mean(axis=1)
    salto = np.zeros(T, bool)
    vel = np.full(T, np.nan)
    prev = None
    for i in range(T):
        if np.isnan(centro[i, 0]):
            continue
        if prev is not None and np.isfinite(tronco) and tronco > 0:
            dt = max(t_s[i] - t_s[prev], 1e-3)
            vel[i] = np.linalg.norm(centro[i] - centro[prev]) / tronco / dt
            salto[i] = vel[i] > max_torsos_por_s
        prev = i
    huecos = [{"inicio": a, "fin": b, "duracion_s": float(t_s[min(b + 1, T - 1)] - t_s[a]) if T > 1 else 0.0}
              for a, b in _runs(~detectado)]
    huecos = [h for h in huecos if h["duracion_s"] >= hueco_min_s]
    return {"detectado": detectado, "salto": salto, "velocidad_centro_torsos_s": vel,
            "largo_tronco_px": tronco, "huecos": huecos}


def verificar_continuidad_angular(serie: np.ndarray, t_s: np.ndarray, max_grados_s: float = 900.0) -> np.ndarray:
    """True en el cuadro cuyo ángulo cambia más rápido que max_grados_s respecto del último válido."""
    out = np.zeros(len(serie), bool)
    prev = None
    for i, v in enumerate(serie):
        if np.isnan(v):
            continue
        if prev is not None:
            dt = max(t_s[i] - t_s[prev], 1e-3)
            out[i] = abs(v - serie[prev]) / dt > max_grados_s
        prev = i
    return out


def validar_proporciones(lm: np.ndarray, valid: np.ndarray, pares, tol: float = 0.35) -> np.ndarray:
    """Consistencia anatómica (generaliza validar_longitud_segmentos de M3): la RAZÓN entre dos
    segmentos de la misma persona (p. ej. muslo/pierna, brazo/antebrazo) es estable y no depende
    de la distancia a la cámara. pares = [((a,b),(c,d)), ...] con índices de landmarks.
    Devuelve (T,) bool: False si algún par se aleja más de tol (relativo) de su mediana."""
    T = len(lm)
    ok = np.ones(T, bool)
    for (a, b), (c, d) in pares:
        v = valid[:, [a, b, c, d]].all(axis=1)
        if v.sum() < 10:
            continue
        s1 = np.linalg.norm(lm[:, a, :2] - lm[:, b, :2], axis=1)
        s2 = np.linalg.norm(lm[:, c, :2] - lm[:, d, :2], axis=1)
        r = s1 / (s2 + 1e-6)
        med = np.median(r[v])
        ok &= ~(v & (np.abs(r - med) > tol * med))
    return ok


def suavizar_trayectorias_ema(serie: np.ndarray, t_s: np.ndarray, tau_s: float = 0.10,
                              hueco_max_s: float = 0.5) -> np.ndarray:
    """Media móvil exponencial causal: y_t = y_{t-1} + a_t (x_t - y_{t-1}), con a_t = 1 - exp(-dt/tau)
    (independiente de los fps). Donde la entrada es NaN la salida también es NaN: el filtro NO
    rellena huecos. Si el hueco supera hueco_max_s, el filtro se reinicia para no arrastrar
    un estado viejo. Nota: la EMA introduce un retardo de aproximadamente tau_s."""
    x = np.asarray(serie, np.float64)
    y = np.full_like(x, np.nan)
    estado, t_prev = None, None
    for i, v in enumerate(x):
        if np.isnan(v):
            continue
        if estado is None or (t_s[i] - t_prev) > hueco_max_s:
            estado = v
        else:
            a = 1.0 - np.exp(-(t_s[i] - t_prev) / tau_s)
            estado = estado + a * (v - estado)
        y[i] = estado
        t_prev = t_s[i]
    return y


def medir_jitter(serie: np.ndarray) -> float:
    """Fluctuación cuadro a cuadro: media de |x[t+1] - 2x[t] + x[t-1]| sobre tripletas válidas
    (segunda diferencia; un movimiento suave da valores bajos, el ruido de estimación los sube)."""
    x = np.asarray(serie, np.float64)
    d2 = x[2:] - 2 * x[1:-1] + x[:-2]
    d2 = d2[np.isfinite(d2)]
    return float(np.mean(np.abs(d2))) if len(d2) else float("nan")


def construir_series_temporales(indices, t_s, lm, valid, angulos_crudos: dict, angulos_validos: dict,
                                angulos_ema: dict, banderas: dict, nombres_landmarks) -> tuple[list, list]:
    """Organiza todo en una tabla (cabecera, filas) lista para CSV.
    Por cuadro: índice, tiempo, detección, banderas, ángulos (crudo / válido / EMA) y los 33
    landmarks (x, y en px de la imagen analizada, visibilidad, confiable)."""
    cab = ["cuadro", "t_s", "persona_detectada"] + list(banderas)
    for k in angulos_crudos:
        cab += [f"{k}_crudo_deg", f"{k}_valido_deg", f"{k}_ema_deg"]
    for n in nombres_landmarks:
        cab += [f"{n}_x", f"{n}_y", f"{n}_vis", f"{n}_ok"]
    filas = []
    f = lambda v: "" if not np.isfinite(v) else f"{v:.3f}"
    for i in range(len(t_s)):
        r = [int(indices[i]), f"{t_s[i]:.4f}", int(np.isfinite(lm[i, 0, 0]))]
        r += [int(b[i]) for b in banderas.values()]
        for k in angulos_crudos:
            r += [f(angulos_crudos[k][i]), f(angulos_validos[k][i]), f(angulos_ema[k][i])]
        for j in range(len(nombres_landmarks)):
            r += [f(lm[i, j, 0]), f(lm[i, j, 1]), f(lm[i, j, 3]), int(valid[i, j])]
        filas.append(r)
    return cab, filas


# ==========================================
# Ejemplo de inicialización independiente:
# ==========================================
if __name__ == "__main__":
    # Simulación Módulo 4: Grabación de una sesión
    tracker_sesion1 = TrackerArticular()

    # Simulamos una sentadilla de 45 cuadros llegando a 110° de flexión
    for angulo in np.sin(np.linspace(0, np.pi, 45)) * 110:
        tracker_sesion1.registrar_angulo(angulo)

    datos_s1 = tracker_sesion1.obtener_serie()
    print(f"Módulo 4 funcionando. Se rastrearon {len(datos_s1)} cuadros.")


# ---------------------------------------------------------------------------
# [Iteración 6] Corrección de intercambios izquierda/derecha en miembro inferior.
# Portado de la rama dev-hito-3 del equipo (src/kinepose/pipeline/tracking.py, commit 51ab5e8),
# sin cambios de lógica. Se aplica sobre los landmarks ANTES de calcular ángulos.
# ---------------------------------------------------------------------------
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
