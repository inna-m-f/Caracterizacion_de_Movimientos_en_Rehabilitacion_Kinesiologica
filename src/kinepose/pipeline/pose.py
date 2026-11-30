"""M3 — Estimación de pose articular (MediaPipe BlazePose) y ángulos biomecánicos."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from kinepose.pipeline.acquisition import abrir_video

LANDMARK_ENUM = mp.solutions.pose.PoseLandmark
LADO = {
    "izq": {
        "hombro": LANDMARK_ENUM.LEFT_SHOULDER,
        "codo": LANDMARK_ENUM.LEFT_ELBOW,
        "muneca": LANDMARK_ENUM.LEFT_WRIST,
        "cadera": LANDMARK_ENUM.LEFT_HIP,
        "rodilla": LANDMARK_ENUM.LEFT_KNEE,
        "tobillo": LANDMARK_ENUM.LEFT_ANKLE,
        "talon": LANDMARK_ENUM.LEFT_HEEL,
        "pie": LANDMARK_ENUM.LEFT_FOOT_INDEX,
    },
    "der": {
        "hombro": LANDMARK_ENUM.RIGHT_SHOULDER,
        "codo": LANDMARK_ENUM.RIGHT_ELBOW,
        "muneca": LANDMARK_ENUM.RIGHT_WRIST,
        "cadera": LANDMARK_ENUM.RIGHT_HIP,
        "rodilla": LANDMARK_ENUM.RIGHT_KNEE,
        "tobillo": LANDMARK_ENUM.RIGHT_ANKLE,
        "talon": LANDMARK_ENUM.RIGHT_HEEL,
        "pie": LANDMARK_ENUM.RIGHT_FOOT_INDEX,
    },
}
CONEXIONES = mp.solutions.pose.POSE_CONNECTIONS


def _rotar(img: np.ndarray, rot: str | None) -> np.ndarray:
    if rot == "cw":
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if rot == "ccw":
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img


def _desrotar_puntos(xy: np.ndarray, rot: str | None, w: int, h: int) -> np.ndarray:
    """Reproyecta coordenadas (N, 2) desde la imagen rotada hacia el tamaño original (w, h)."""
    x, y = xy[:, 0].copy(), xy[:, 1].copy()
    if rot == "cw":
        return np.stack([y, h - 1 - x], axis=1)
    if rot == "ccw":
        return np.stack([w - 1 - y, x], axis=1)
    return xy


def estimar_pose_video(
    ruta: str | Path,
    ancho_max: int = 720,
    complejidad: int = 1,
    roi_fn: Callable | None = None,
    escala_mascara: float = 0.25,
    callback: Callable[[int, np.ndarray, np.ndarray], None] | None = None,
    progress_cb: Callable[[int], None] | None = None,
    rotacion: str | None = None,
    max_cuadros: int | None = None,
    paso: int = 1,
    modo_estatico: bool = False,
) -> dict:
    """Ejecuta MediaPipe Pose cuadro a cuadro sobre un video."""
    cap = abrir_video(ruta)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n_total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    pose = mp.solutions.pose.Pose(
        static_image_mode=modo_estatico,
        model_complexity=complejidad,
        enable_segmentation=True,
        smooth_landmarks=not modo_estatico,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    lms: list[np.ndarray] = []
    mascaras: list[np.ndarray] = []
    idx = 0
    tam: tuple[int, int] | None = None

    try:
        while True:
            ok, bgr = cap.read()
            if not ok or (max_cuadros and len(lms) >= max_cuadros):
                break
            if idx % paso != 0:
                idx += 1
                continue
            if bgr.shape[1] > ancho_max:
                scale = ancho_max / bgr.shape[1]
                bgr = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            height, width = rgb.shape[:2]
            tam = (width, height)

            x0, y0, sub = 0, 0, rgb
            if roi_fn is not None:
                roi = roi_fn(rgb, idx)
                if roi is not None:
                    x0, y0, rw, rh = roi
                    sub = np.ascontiguousarray(rgb[y0 : y0 + rh, x0 : x0 + rw])

            sub_h, sub_w = sub.shape[:2]
            sub_rot = np.ascontiguousarray(_rotar(sub, rotacion))
            res = pose.process(sub_rot)

            arr = np.full((33, 4), np.nan, dtype=np.float32)
            mask = np.zeros((max(1, int(height * escala_mascara)), max(1, int(width * escala_mascara))), dtype=np.uint8)

            if res.pose_landmarks:
                hr, wr = sub_rot.shape[:2]
                raw = np.array(
                    [(p.x * wr, p.y * hr, p.z * wr, p.visibility) for p in res.pose_landmarks.landmark],
                    dtype=np.float32,
                )
                raw[:, :2] = _desrotar_puntos(raw[:, :2], rotacion, sub_w, sub_h)
                raw[:, 0] += x0
                raw[:, 1] += y0
                arr[:] = raw

            if res.segmentation_mask is not None:
                full = np.zeros((height, width), dtype=np.float32)
                seg = res.segmentation_mask
                if rotacion == "cw":
                    seg = cv2.rotate(seg, cv2.ROTATE_90_COUNTERCLOCKWISE)
                elif rotacion == "ccw":
                    seg = cv2.rotate(seg, cv2.ROTATE_90_CLOCKWISE)
                full[y0 : y0 + sub_h, x0 : x0 + sub_w] = seg
                mask = cv2.resize((full > 0.5).astype(np.uint8) * 255, mask.shape[::-1], interpolation=cv2.INTER_NEAREST)

            fuera = (arr[:, 0] < 0) | (arr[:, 0] >= width) | (arr[:, 1] < 0) | (arr[:, 1] >= height)
            arr[fuera, 3] = np.minimum(arr[fuera, 3], 0.0)

            lms.append(arr)
            mascaras.append(mask)
            if callback:
                callback(idx, rgb, arr)
            if progress_cb and idx % 10 == 0:
                progress_cb(min(99, int(idx / n_total * 100)))
            idx += 1
    finally:
        cap.release()
        pose.close()

    if not lms:
        raise ValueError(f"No se pudieron extraer cuadros para estimación de pose en {ruta}")

    if progress_cb:
        progress_cb(100)

    return {
        "landmarks": np.stack(lms),
        "mascaras_dl": np.stack(mascaras),
        "fps": fps / paso,
        "tam": tam,
        "ruta": str(ruta),
        "rotacion": rotacion,
    }


def elegir_rotacion(ruta: str | Path, n_muestra: int = 60, paso: int = 5, **kw) -> tuple[str | None, dict]:
    """Evalúa las 3 orientaciones (None, cw, ccw) y devuelve la de mayor visibilidad en piernas."""
    puntajes: dict[str | None, float] = {}
    piernas = [23, 24, 25, 26, 27, 28]
    for rot in (None, "cw", "ccw"):
        r = estimar_pose_video(ruta, rotacion=rot, max_cuadros=n_muestra, paso=paso, **kw)
        vis = r["landmarks"][:, piernas, 3]
        puntajes[rot] = float(np.nan_to_num(vis, nan=0.0).mean())
    mejor = max(puntajes, key=lambda k: puntajes[k])
    return mejor, puntajes


def angulo_3p(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Calcula el ángulo ABC en grados (vértice en b). 180° = segmento recto."""
    v1, v2 = a - b, c - b
    cos = np.sum(v1 * v2, axis=-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def angulo_con_referencia(p_ini: np.ndarray, p_fin: np.ndarray, ref_deg: float = 0.0) -> np.ndarray:
    """Inclinación del segmento p_ini->p_fin respecto a una referencia en grados."""
    d = p_fin - p_ini
    ang = np.degrees(np.arctan2(-d[:, 1], d[:, 0]))
    return np.abs(((ang - ref_deg) + 180.0) % 360.0 - 180.0)


def lado_mas_visible(lm: np.ndarray) -> str:
    """Selecciona el lado corporal (izq/der) con mayor visibilidad media de cadera-rodilla-tobillo."""
    vis = {
        lado: float(np.nan_to_num(lm[:, [int(LADO[lado][k]) for k in ("cadera", "rodilla", "tobillo")], 3], nan=0.0).mean())
        for lado in LADO
    }
    return max(vis, key=lambda k: vis[k])


def calcular_angulos_articulares(
    lm: np.ndarray,
    lado: str | None = None,
    vis_min: float = 0.5,
    ref_horizontal_deg: float = 0.0,
) -> dict:
    """Calcula series temporales de ángulos de rodilla, cadera, tronco, muslo y pierna."""
    lado = lado or lado_mas_visible(lm)
    idx = {k: int(v) for k, v in LADO[lado].items()}

    def pt(k: str) -> np.ndarray:
        return lm[:, idx[k], :2]

    def visible(*ks: str) -> np.ndarray:
        return np.all([lm[:, idx[k], 3] >= vis_min for k in ks], axis=0)

    def mask(serie: np.ndarray, *ks: str) -> np.ndarray:
        out = serie.astype(np.float64)
        out[~visible(*ks)] = np.nan
        return out

    return {
        "lado": lado,
        "rodilla": mask(angulo_3p(pt("cadera"), pt("rodilla"), pt("tobillo")), "cadera", "rodilla", "tobillo"),
        "cadera": mask(angulo_3p(pt("hombro"), pt("cadera"), pt("rodilla")), "hombro", "cadera", "rodilla"),
        "tronco": mask(angulo_con_referencia(pt("cadera"), pt("hombro"), ref_horizontal_deg + 90.0), "hombro", "cadera"),
        "hombro": mask(angulo_3p(pt("cadera"), pt("hombro"), pt("codo")), "cadera", "hombro", "codo"),
        "codo": mask(angulo_3p(pt("hombro"), pt("codo"), pt("muneca")), "hombro", "codo", "muneca"),
        "muslo": mask(angulo_con_referencia(pt("cadera"), pt("rodilla"), ref_horizontal_deg), "cadera", "rodilla"),
        "pierna": mask(angulo_con_referencia(pt("rodilla"), pt("tobillo"), ref_horizontal_deg), "rodilla", "tobillo"),
    }


def validar_longitud_segmentos(lm: np.ndarray, lado: str, tol: float = 0.35) -> np.ndarray:
    """Consistencia anatómica invariante a escala usando la razón muslo/tibia."""
    idx = {k: int(v) for k, v in LADO[lado].items()}
    muslo = np.linalg.norm(lm[:, idx["cadera"], :2] - lm[:, idx["rodilla"], :2], axis=1)
    tibia = np.linalg.norm(lm[:, idx["rodilla"], :2] - lm[:, idx["tobillo"], :2], axis=1)
    razon = muslo / (tibia + 1e-6)
    if np.all(np.isnan(razon)):
        return np.ones(len(lm), dtype=bool)
    med = float(np.nanmedian(razon))
    validos = ~(np.abs(razon - med) > tol * med)
    return validos | np.isnan(razon)


def dibujar_esqueleto(
    img: np.ndarray,
    lm_frame: np.ndarray,
    vis_min: float = 0.5,
    color: tuple[int, int, int] = (0, 255, 200),
    grosor: int = 3,
    destacar: set[int] | None = None,
) -> np.ndarray:
    """Dibuja el esqueleto 2D completo de MediaPipe sobre una copia del cuadro."""
    out = img.copy()
    pts = lm_frame[:, :2]
    vis = lm_frame[:, 3]
    for a, b in CONEXIONES:
        if vis[a] >= vis_min and vis[b] >= vis_min and not np.isnan(pts[[a, b]]).any():
            cv2.line(out, tuple(map(int, pts[a])), tuple(map(int, pts[b])), color, grosor, cv2.LINE_AA)
    for k in range(33):
        if vis[k] >= vis_min and not np.isnan(pts[k]).any():
            r = 7 if destacar and k in destacar else 4
            c = (255, 80, 80) if destacar and k in destacar else color
            cv2.circle(out, tuple(map(int, pts[k])), r, c, -1)
    return out
