"""
M3 - Estimación de pose y tracking articular (KinePose)

    estimar_pose_video(ruta)            -> dict con landmarks (T,33,4) en píxeles + visibilidad,
                                           máscara de segmentación DL (reducida) y metadatos
    calcular_angulos_articulares(lm)    -> series de ángulos (rodilla, cadera, tronco, pierna)
    suavizar_senales_temporales(serie)  -> interpolación de huecos + Savitzky-Golay
    validar_longitud_segmentos(lm)      -> descarta cuadros con segmentos anatómicamente imposibles

Usa MediaPipe Pose (BlazePose, 33 landmarks).

[Iteración 1] Compatibilidad de versiones de MediaPipe:
    - mediapipe <= 0.10.21 trae la API "legacy" (mp.solutions.pose) con el modelo incluido.
    - mediapipe >= 0.10.31 ELIMINÓ mp.solutions; solo queda la API Tasks (PoseLandmarker),
      que necesita un archivo de modelo .task y, para video, running_mode=VIDEO + detect_for_video().
    Antes, este módulo hacía `mp.solutions.pose.PoseLandmark` al importarse, por lo que fallaba
    con versiones nuevas. Ahora los índices y conexiones están definidos localmente y la
    inferencia pasa por EstimadorPose, que elige el backend disponible y lo registra.
"""
from __future__ import annotations

import os
from enum import IntEnum

import cv2
import numpy as np
from scipy.signal import savgol_filter


class L(IntEnum):
    """Índices de los 33 landmarks de BlazePose (mismos nombres que mp.solutions.pose.PoseLandmark)."""
    NOSE = 0; LEFT_EYE_INNER = 1; LEFT_EYE = 2; LEFT_EYE_OUTER = 3; RIGHT_EYE_INNER = 4; RIGHT_EYE = 5
    RIGHT_EYE_OUTER = 6; LEFT_EAR = 7; RIGHT_EAR = 8; MOUTH_LEFT = 9; MOUTH_RIGHT = 10
    LEFT_SHOULDER = 11; RIGHT_SHOULDER = 12; LEFT_ELBOW = 13; RIGHT_ELBOW = 14; LEFT_WRIST = 15
    RIGHT_WRIST = 16; LEFT_PINKY = 17; RIGHT_PINKY = 18; LEFT_INDEX = 19; RIGHT_INDEX = 20
    LEFT_THUMB = 21; RIGHT_THUMB = 22; LEFT_HIP = 23; RIGHT_HIP = 24; LEFT_KNEE = 25; RIGHT_KNEE = 26
    LEFT_ANKLE = 27; RIGHT_ANKLE = 28; LEFT_HEEL = 29; RIGHT_HEEL = 30; LEFT_FOOT_INDEX = 31
    RIGHT_FOOT_INDEX = 32


# índices por lado ("izq"/"der" = lado anatómico del sujeto según MediaPipe)
LADO = {
    "izq": dict(hombro=L.LEFT_SHOULDER, codo=L.LEFT_ELBOW, muneca=L.LEFT_WRIST, cadera=L.LEFT_HIP,
                rodilla=L.LEFT_KNEE, tobillo=L.LEFT_ANKLE, talon=L.LEFT_HEEL, pie=L.LEFT_FOOT_INDEX),
    "der": dict(hombro=L.RIGHT_SHOULDER, codo=L.RIGHT_ELBOW, muneca=L.RIGHT_WRIST, cadera=L.RIGHT_HIP,
                rodilla=L.RIGHT_KNEE, tobillo=L.RIGHT_ANKLE, talon=L.RIGHT_HEEL, pie=L.RIGHT_FOOT_INDEX),
}
# Mismas 35 conexiones que mp.solutions.pose.POSE_CONNECTIONS
CONEXIONES = frozenset([
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10), (11, 12), (11, 13),
    (13, 15), (15, 17), (15, 19), (15, 21), (17, 19), (12, 14), (14, 16), (16, 18), (16, 20),
    (16, 22), (18, 20), (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32)])


# ---------------------------------------------------------------------------
# Backend de MediaPipe (legacy o Tasks), elegido automáticamente
# ---------------------------------------------------------------------------
class EstimadorPose:
    """Envoltorio único de MediaPipe Pose para todo el proyecto.

    backend="auto": usa la API Tasks (PoseLandmarker, modo VIDEO, detect_for_video) si existe el
    archivo de modelo `ruta_modelo_tasks`; si no, usa la API legacy (mp.solutions.pose) cuando la
    versión instalada la trae. Si no hay ninguna de las dos, lanza un error explicativo.

    procesar(rgb, ts_ms) -> (lm, presencia, mascara)
        lm: (33, 4) float32 = x_px, y_px, z (escala de x), visibilidad; NaN si no hay persona.
        presencia: (33,) (solo Tasks; NaN en legacy).
        mascara: probabilidad de persona (H, W) float32 o None.
    """

    def __init__(self, modo_video: bool = True, complejidad: int = 1, min_deteccion: float = 0.5,
                 min_seguimiento: float = 0.5, min_presencia: float = 0.5, segmentacion: bool = False,
                 ruta_modelo_tasks: str | None = None, backend: str = "auto"):
        import mediapipe as mp
        self._mp = mp
        self.version_mediapipe = getattr(mp, "__version__", "desconocida")
        self.modo_video = modo_video
        self.segmentacion = segmentacion
        self._ultimo_ts = -1
        tiene_legacy = getattr(mp, "solutions", None) is not None and hasattr(mp.solutions, "pose")
        modelo_ok = bool(ruta_modelo_tasks) and os.path.exists(ruta_modelo_tasks)
        if backend == "auto":
            backend = "tasks" if modelo_ok else ("legacy" if tiene_legacy else None)
        if backend is None:
            raise RuntimeError(
                f"MediaPipe {self.version_mediapipe} no incluye mp.solutions y no se encontró el modelo "
                f"'{ruta_modelo_tasks}'. Descargue pose_landmarker_full.task (ver README) o instale "
                f"mediapipe==0.10.21 (Python 3.9-3.12).")
        self.backend = backend
        if backend == "legacy":
            self._pose = mp.solutions.pose.Pose(
                static_image_mode=not modo_video, model_complexity=complejidad,
                smooth_landmarks=modo_video, enable_segmentation=segmentacion,
                min_detection_confidence=min_deteccion, min_tracking_confidence=min_seguimiento)
            self.modelo = f"BlazePose GHUM (legacy mp.solutions.pose, model_complexity={complejidad})"
        elif backend == "tasks":
            if not modelo_ok:
                raise RuntimeError(f"No existe el modelo de MediaPipe Tasks: {ruta_modelo_tasks}")
            from mediapipe.tasks import python as mp_tasks
            from mediapipe.tasks.python import vision
            modo = vision.RunningMode.VIDEO if modo_video else vision.RunningMode.IMAGE
            opciones = vision.PoseLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(model_asset_path=ruta_modelo_tasks),
                running_mode=modo, num_poses=1, min_pose_detection_confidence=min_deteccion,
                min_pose_presence_confidence=min_presencia, min_tracking_confidence=min_seguimiento,
                output_segmentation_masks=segmentacion)
            self._pose = vision.PoseLandmarker.create_from_options(opciones)
            self.modelo = f"PoseLandmarker Tasks ({os.path.basename(ruta_modelo_tasks)})"
        else:
            raise ValueError("backend debe ser 'auto', 'legacy' o 'tasks'")

    def descripcion(self) -> dict:
        return {"mediapipe": self.version_mediapipe, "backend": self.backend, "modelo": self.modelo,
                "modo": "VIDEO (seguimiento entre cuadros)" if self.modo_video else "IMAGEN (cuadro a cuadro)"}

    def procesar(self, rgb: np.ndarray, ts_ms: float | None = None):
        h, w = rgb.shape[:2]
        rgb = np.ascontiguousarray(rgb)
        lm = np.full((33, 4), np.nan, np.float32)
        pres = np.full(33, np.nan, np.float32)
        mascara = None
        if self.backend == "legacy":
            res = self._pose.process(rgb)
            if res.pose_landmarks:
                lm[:] = [(p.x * w, p.y * h, p.z * w, p.visibility) for p in res.pose_landmarks.landmark]
            if self.segmentacion and res.segmentation_mask is not None:
                mascara = res.segmentation_mask.astype(np.float32)
        else:
            imagen = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
            if self.modo_video:
                # detect_for_video exige marcas de tiempo (ms) enteras y estrictamente crecientes
                ts = int(round(ts_ms if ts_ms is not None else self._ultimo_ts + 33))
                ts = max(ts, self._ultimo_ts + 1)
                self._ultimo_ts = ts
                res = self._pose.detect_for_video(imagen, ts)
            else:
                res = self._pose.detect(imagen)
            if res.pose_landmarks:
                pts = res.pose_landmarks[0]
                lm[:] = [(p.x * w, p.y * h, p.z * w, p.visibility if p.visibility is not None else np.nan)
                         for p in pts]
                pres[:] = [p.presence if p.presence is not None else np.nan for p in pts]
            if self.segmentacion and res.segmentation_masks:
                mascara = res.segmentation_masks[0].numpy_view().astype(np.float32).squeeze()
        return lm, pres, mascara

    def close(self):
        try:
            self._pose.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def abrir_video(ruta: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(ruta)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)     # videos de celular grabados en vertical
    return cap


def _rotar(img, rot):
    if rot == "cw":
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if rot == "ccw":
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def _desrotar_puntos(xy, rot, w, h):
    """Lleva puntos (N,2) de la imagen rotada a la imagen original de tamaño (w,h)."""
    x, y = xy[:, 0].copy(), xy[:, 1].copy()
    if rot == "cw":       # rotada: x' = h-1-y, y' = x
        return np.stack([y, h - 1 - x], 1)
    if rot == "ccw":      # rotada: x' = y, y' = w-1-x
        return np.stack([w - 1 - y, x], 1)
    return xy


def estimar_pose_video(ruta: str, ancho_max: int = 720, complejidad: int = 1, roi_fn=None,
                       escala_mascara: float = 0.25, callback=None, rotacion: str | None = None,
                       max_cuadros: int | None = None, paso: int = 1, modo_estatico: bool = False,
                       ruta_modelo_tasks: str | None = None) -> dict:
    """Corre MediaPipe Pose cuadro a cuadro.
    roi_fn(frame_rgb, i) -> (x,y,w,h) opcional: si se entrega, la pose se estima dentro del
    recorte (ROI de M2) y se re-proyecta a coordenadas de la imagen completa."""
    cap = abrir_video(ruta)
    fps = cap.get(cv2.CAP_PROP_FPS)
    # modo_estatico=True: detección independiente en cada cuadro (sin tracking interno).
    # Más lento, pero un cuadro malo no contamina a los siguientes y el resultado es reproducible.
    pose = EstimadorPose(modo_video=not modo_estatico, complejidad=complejidad, segmentacion=True,
                         ruta_modelo_tasks=ruta_modelo_tasks)
    lms, mascaras = [], []
    i = 0
    tam = None
    while True:
        ok, bgr = cap.read()
        if not ok or (max_cuadros and len(lms) >= max_cuadros):
            break
        if i % paso:
            i += 1
            continue
        if bgr.shape[1] > ancho_max:
            s = ancho_max / bgr.shape[1]
            bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        H, W = rgb.shape[:2]
        tam = (W, H)
        x0, y0, sub = 0, 0, rgb
        if roi_fn is not None:
            roi = roi_fn(rgb, i)
            if roi is not None:
                x0, y0, w, h = roi
                sub = np.ascontiguousarray(rgb[y0:y0 + h, x0:x0 + w])
        # Rotación geométrica: MediaPipe está entrenado con personas de pie; en ejercicios
        # acostados, girar 90° el cuadro mejora mucho la detección.
        h_, w_ = sub.shape[:2]
        sub_r = np.ascontiguousarray(_rotar(sub, rotacion))
        raw, _, seg_prob = pose.procesar(sub_r, cap.get(cv2.CAP_PROP_POS_MSEC))
        arr = np.full((33, 4), np.nan, np.float32)
        mask = np.zeros((int(H * escala_mascara), int(W * escala_mascara)), np.uint8)
        if not np.isnan(raw[0, 0]):
            raw[:, :2] = _desrotar_puntos(raw[:, :2], rotacion, w_, h_)
            raw[:, 0] += x0
            raw[:, 1] += y0
            arr[:] = raw
        if seg_prob is not None:
            full = np.zeros((H, W), np.float32)
            seg = seg_prob
            if rotacion == "cw":
                seg = cv2.rotate(seg, cv2.ROTATE_90_COUNTERCLOCKWISE)
            elif rotacion == "ccw":
                seg = cv2.rotate(seg, cv2.ROTATE_90_CLOCKWISE)
            full[y0:y0 + h_, x0:x0 + w_] = seg
            mask = cv2.resize((full > 0.5).astype(np.uint8) * 255, mask.shape[::-1], interpolation=cv2.INTER_NEAREST)
        # visibilidad efectiva = 0 si el punto cae fuera de la imagen (MediaPipe lo "imagina")
        fuera = (arr[:, 0] < 0) | (arr[:, 0] >= W) | (arr[:, 1] < 0) | (arr[:, 1] >= H)
        arr[fuera, 3] = np.minimum(arr[fuera, 3], 0.0)
        lms.append(arr)
        mascaras.append(mask)
        if callback:
            callback(i, rgb, arr)
        i += 1
    cap.release()
    pose.close()
    return {"landmarks": np.stack(lms), "mascaras_dl": np.stack(mascaras), "fps": fps / paso,
            "tam": tam, "ruta": ruta, "rotacion": rotacion}


def elegir_rotacion(ruta: str, n_muestra: int = 60, paso: int = 5, **kw) -> tuple[str | None, dict]:
    """Prueba las 3 orientaciones sobre una muestra de cuadros y elige la que da más
    detecciones con mejor visibilidad media de cadera-rodilla-tobillo."""
    puntajes = {}
    piernas = [23, 24, 25, 26, 27, 28]
    for rot in (None, "cw", "ccw"):
        r = estimar_pose_video(ruta, rotacion=rot, max_cuadros=n_muestra, paso=paso, **kw)
        v = r["landmarks"][:, piernas, 3]
        puntajes[rot] = float(np.nan_to_num(v, nan=0).mean())
    return max(puntajes, key=puntajes.get), puntajes


# ---------------------------------------------------------------------------
# Geometría
# ---------------------------------------------------------------------------
def angulo_3p(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Ángulo ABC en grados (vértice en b) para arreglos (T,2). 180° = segmento recto."""
    v1, v2 = a - b, c - b
    cos = np.sum(v1 * v2, axis=-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def angulo_con_referencia(p_ini: np.ndarray, p_fin: np.ndarray, ref_deg: float = 0.0) -> np.ndarray:
    """Inclinación del segmento p_ini->p_fin respecto a una dirección de referencia (grados,
    0 = horizontal en la imagen). Devuelve el ángulo en [0, 180)."""
    d = p_fin - p_ini
    ang = np.degrees(np.arctan2(-d[:, 1], d[:, 0]))      # eje y de la imagen hacia abajo
    return np.abs(((ang - ref_deg) + 180) % 360 - 180)


def lado_mas_visible(lm: np.ndarray) -> str:
    """Elige el lado (izq/der) cuyos landmarks de pierna son más visibles a la cámara."""
    vis = {s: np.nanmean(lm[:, [int(LADO[s][k]) for k in ("cadera", "rodilla", "tobillo")], 3]) for s in LADO}
    return max(vis, key=vis.get)


def calcular_angulos_articulares(lm: np.ndarray, lado: str | None = None, vis_min: float = 0.5,
                                 ref_horizontal_deg: float = 0.0) -> dict:
    """Ángulos por cuadro (NaN si los puntos no son confiables).
    rodilla: cadera-rodilla-tobillo (180 = extendida)
    cadera : hombro-cadera-rodilla  (180 = extendida)
    tronco : inclinación hombro-cadera respecto a la vertical
    muslo / pierna: inclinación del segmento respecto a la horizontal de referencia
                    (p. ej. la camilla detectada con Hough), útil en ejercicios acostados."""
    lado = lado or lado_mas_visible(lm)
    idx = {k: int(v) for k, v in LADO[lado].items()}
    P = lambda k: lm[:, idx[k], :2]
    V = lambda *ks: np.all([lm[:, idx[k], 3] >= vis_min for k in ks], axis=0)

    def mask(serie, *ks):
        s = serie.astype(np.float64)
        s[~V(*ks)] = np.nan
        return s

    out = {
        "lado": lado,
        "rodilla": mask(angulo_3p(P("cadera"), P("rodilla"), P("tobillo")), "cadera", "rodilla", "tobillo"),
        "cadera": mask(angulo_3p(P("hombro"), P("cadera"), P("rodilla")), "hombro", "cadera", "rodilla"),
        "tronco": mask(angulo_con_referencia(P("cadera"), P("hombro"), ref_horizontal_deg + 90), "hombro", "cadera"),
        "muslo": mask(angulo_con_referencia(P("cadera"), P("rodilla"), ref_horizontal_deg), "cadera", "rodilla"),
        "pierna": mask(angulo_con_referencia(P("rodilla"), P("tobillo"), ref_horizontal_deg), "rodilla", "tobillo"),
    }
    return out


# ---------------------------------------------------------------------------
# [Iteración 1] Ángulos clínicos genéricos, definidos por ejercicio (config_kinepose.DEF_ANGULOS)
# ---------------------------------------------------------------------------
def lado_mas_visible_puntos(lm: np.ndarray, claves) -> str:
    """Como lado_mas_visible, pero con los puntos que usa el ejercicio (p. ej. brazo en vez de pierna)."""
    vis = {}
    for s in LADO:
        v = lm[:, [int(LADO[s][k]) for k in claves], 3]
        vis[s] = float(np.nanmean(v)) if np.isfinite(v).any() else -1.0
    return max(vis, key=vis.get)


def angulo_clinico(lm: np.ndarray, definicion: dict, lado: str, vis_min: float = 0.5) -> np.ndarray:
    """Serie (T,) de un ángulo en convención clínica 2D. NaN cuando algún punto necesario no
    supera la visibilidad mínima o cae fuera de la imagen (no se inventan mediciones).

    definicion["tipo"]:
      "flexion"              180° - ángulo interno de 3 puntos (0° = segmento extendido)
      "interno"              ángulo interno de 3 puntos (p. ej. elevación del brazo: cadera-hombro-codo)
      "inclinacion_vertical" inclinación del segmento p0->p1 respecto a la vertical de la imagen
    """
    idx = [int(LADO[lado][k]) for k in definicion["puntos"]]
    P = [lm[:, i, :2].astype(np.float64) for i in idx]
    if definicion["tipo"] == "flexion":
        v = 180.0 - angulo_3p(*P)
    elif definicion["tipo"] == "interno":
        v = angulo_3p(*P)
    elif definicion["tipo"] == "inclinacion_vertical":
        v = angulo_con_referencia(P[0], P[1], 90.0)
    else:
        raise ValueError(f"tipo de ángulo desconocido: {definicion['tipo']}")
    ok = np.all([lm[:, i, 3] >= vis_min for i in idx], axis=0)
    v = v.astype(np.float64)
    v[~ok] = np.nan
    return v


def validar_longitud_segmentos(lm: np.ndarray, lado: str, tol: float = 0.35) -> np.ndarray:
    """Regla de consistencia anatómica: la RAZÓN muslo/tibia es propia de la persona y no
    depende de la distancia a la cámara (invariante a escala, sirve aunque la cámara se mueva).
    Marca como inválido el cuadro cuya razón se aleja más de `tol` (relativo) de la mediana."""
    idx = {k: int(v) for k, v in LADO[lado].items()}
    muslo = np.linalg.norm(lm[:, idx["cadera"], :2] - lm[:, idx["rodilla"], :2], axis=1)
    tibia = np.linalg.norm(lm[:, idx["rodilla"], :2] - lm[:, idx["tobillo"], :2], axis=1)
    razon = muslo / (tibia + 1e-6)
    med = np.nanmedian(razon)
    validos = ~(np.abs(razon - med) > tol * med)
    return validos | np.isnan(razon)     # sin datos no es "inválido": ya es NaN


def suavizar_senales_temporales(serie: np.ndarray, fps: float = 30, ventana_s: float = 0.33,
                                orden: int = 2, hueco_max_s: float = 0.5) -> np.ndarray:
    """Interpola huecos cortos (pérdidas de tracking), elimina picos aislados con un filtro
    de mediana (outliers de MediaPipe) y luego aplica Savitzky-Golay (suaviza sin desfasar)."""
    from scipy.signal import medfilt
    s = np.asarray(serie, np.float64).copy()
    n = len(s)
    ok = ~np.isnan(s)
    if ok.sum() < 5:
        return s
    t = np.arange(n)
    interp = np.interp(t, t[ok], s[ok])
    # no inventar datos en huecos largos
    hueco_max = int(hueco_max_s * fps)
    run = 0
    largos = np.zeros(n, bool)
    for i in range(n + 1):
        if i < n and not ok[i]:
            run += 1
        else:
            if run > hueco_max:
                largos[i - run:i] = True
            run = 0
    win = max(5, int(ventana_s * fps) | 1)
    out = savgol_filter(medfilt(interp, 7), win, orden)
    out[largos] = np.nan
    out[: np.argmax(ok)] = np.nan
    out[n - np.argmax(ok[::-1]):] = np.nan
    return out


# ---------------------------------------------------------------------------
# Visualización
# ---------------------------------------------------------------------------
def dibujar_esqueleto(img, lm_frame, vis_min=0.5, color=(0, 255, 200), grosor=3, destacar=None):
    out = img.copy()
    pts = lm_frame[:, :2]
    vis = lm_frame[:, 3]
    for a, b in CONEXIONES:
        if vis[a] >= vis_min and vis[b] >= vis_min and not np.isnan(pts[[a, b]]).any():
            cv2.line(out, tuple(map(int, pts[a])), tuple(map(int, pts[b])), color, grosor, cv2.LINE_AA)
    for k in range(33):
        if vis[k] >= vis_min and not np.isnan(pts[k]).any():
            r = 7 if destacar and k in destacar else 4
            cv2.circle(out, tuple(map(int, pts[k])), r, (255, 80, 80) if destacar and k in destacar else color, -1)
    return out


def detectar_repeticiones(serie: np.ndarray, fps: float, tipo: str = "valle", prominencia: float = 10,
                          dist_min_s: float = 1.0, dur_min_s: float = 1.5) -> list[dict]:
    """Segmenta el ejercicio en repeticiones a partir de la curva angular suavizada.
    tipo='valle': el punto de máximo esfuerzo es el ángulo mínimo (flexión).
    Cada repetición va de un extremo opuesto al siguiente, pasando por el pico detectado."""
    from scipy.signal import find_peaks
    s = np.asarray(serie, np.float64)
    ok = ~np.isnan(s)
    if ok.sum() < 10:
        return []
    x = np.interp(np.arange(len(s)), np.flatnonzero(ok), s[ok])
    sig = -x if tipo == "valle" else x
    picos, _ = find_peaks(sig, prominence=prominencia, distance=int(dist_min_s * fps))
    reps = []
    for k, p in enumerate(picos):
        ini = picos[k - 1] if k > 0 else 0
        fin = picos[k + 1] if k + 1 < len(picos) else len(s) - 1
        a = ini + int(np.argmax(-sig[ini:p] if p > ini else [0]))      # extremo opuesto antes
        b = p + int(np.argmax(-sig[p:fin + 1]))                         # extremo opuesto después
        seg = s[a:b + 1]
        bajada, subida = abs(x[a] - x[p]), abs(x[b] - x[p])
        reps.append({"inicio": int(a), "pico": int(p), "fin": int(b),
                     "angulo_pico": float(x[p]), "rom": float(np.nanmax(seg) - np.nanmin(seg)),
                     "duracion_s": (b - a) / fps,
                     # completa = vuelve al menos al 60 % de la posición inicial
                     "completa": bool(subida >= 0.6 * bajada and bajada >= 0.6 * subida)})
    return [r for r in reps if r["duracion_s"] >= dur_min_s]


# ---------------------------------------------------------------------------
# [Iteración 3] Segmentación de repeticiones robusta a pausas y a amplitudes distintas
# ---------------------------------------------------------------------------
def segmentar_repeticiones(serie: np.ndarray, fps: float, prom_min: float = 8.0, prom_rel: float = 0.4,
                           dist_min_s: float = 1.0, dur_min_s: float = 1.0, umbral_reposo: float = 0.10,
                           rango_min: float = 10.0, hueco_max_s: float = 0.5) -> list[dict]:
    """Repeticiones sobre un ángulo en convención clínica (el esfuerzo es un PICO).

    Diferencias con detectar_repeticiones (Iteración 1):
      - prominencia relativa al rango del ejercicio: max(prom_min, prom_rel * (p95 - p5)), así un
        ejercicio de 20° de recorrido y otro de 170° se segmentan con el mismo criterio;
      - la repetición se RECORTA a su fase activa: empieza cuando el ángulo supera el reposo previo
        en umbral_reposo * amplitud y termina cuando vuelve a él. Las pausas entre repeticiones no
        quedan dentro de la repetición (antes producían "repeticiones" de 20 s);
      - huecos sin medición más largos que hueco_max_s no se interpolan: cortan la señal;
      - se marca como "atipica" la repetición cuya duración o rango se aleja mucho de la mediana.
    Devuelve índices (inicio, pico, fin) sobre la serie, rango, duración y banderas."""
    from scipy.signal import find_peaks
    s = np.asarray(serie, np.float64)
    ok = np.isfinite(s)
    if ok.sum() < max(10, int(dur_min_s * fps)):
        return []
    rango = float(np.percentile(s[ok], 95) - np.percentile(s[ok], 5))
    if rango < rango_min:
        return []
    t = np.arange(len(s))
    x = np.interp(t, t[ok], s[ok])
    # huecos largos: no se buscan picos ni bordes a través de ellos
    largo = np.zeros(len(s), bool)
    hmax = int(hueco_max_s * fps)
    ini = None
    for i, v in enumerate(list(ok) + [True]):
        if not v and ini is None:
            ini = i
        elif v and ini is not None:
            if i - ini > hmax:
                largo[ini:i] = True
            ini = None
    prom = max(prom_min, prom_rel * rango)
    picos, _ = find_peaks(np.where(largo, -1e9, x), prominence=prom, distance=max(1, int(dist_min_s * fps)))
    reps = []
    for k, p in enumerate(picos):
        a0 = picos[k - 1] if k > 0 else 0
        b0 = picos[k + 1] if k + 1 < len(picos) else len(s) - 1
        # no cruzar huecos largos
        izq = np.flatnonzero(largo[a0:p])
        a0 = a0 + izq[-1] + 1 if len(izq) else a0
        der = np.flatnonzero(largo[p:b0 + 1])
        b0 = p + der[0] - 1 if len(der) else b0
        lb = a0 + int(np.argmin(x[a0:p + 1]))          # reposo antes
        rb = p + int(np.argmin(x[p:b0 + 1]))           # reposo después
        amp_i, amp_d = x[p] - x[lb], x[p] - x[rb]
        if max(amp_i, amp_d) < prom_min:
            continue
        # fase activa: desde que sale del reposo hasta que vuelve a él
        sube = np.flatnonzero(x[lb:p + 1] <= x[lb] + umbral_reposo * amp_i)
        baja = np.flatnonzero(x[p:rb + 1] <= x[rb] + umbral_reposo * amp_d)
        i0 = lb + int(sube[-1]) if len(sube) else lb
        i1 = p + int(baja[0]) if len(baja) else rb
        seg = s[i0:i1 + 1]
        dur = (i1 - i0) / fps
        if dur < dur_min_s:
            continue
        # rango: del reposo (el menor de los dos lados) al pico; no se usa el tramo recortado, que
        # por construcción empieza un poco sobre el reposo y subestimaría el rango
        reps.append({"inicio": int(i0), "pico": int(p), "fin": int(i1), "angulo_pico": float(x[p]),
                     "angulo_reposo": float(min(x[lb], x[rb])),
                     "rom": float(x[p] - min(x[lb], x[rb])), "duracion_s": float(dur),
                     "validos_pct": float(np.isfinite(seg).mean() * 100),
                     "completa": bool(amp_d >= 0.6 * amp_i and amp_i >= 0.6 * amp_d)})
    if reps:
        md = np.median([r["duracion_s"] for r in reps])
        mr = np.median([r["rom"] for r in reps])
        for r in reps:
            r["atipica"] = bool(r["duracion_s"] > 2.5 * md or r["duracion_s"] < 0.4 * md or r["rom"] < 0.5 * mr)
    return reps
