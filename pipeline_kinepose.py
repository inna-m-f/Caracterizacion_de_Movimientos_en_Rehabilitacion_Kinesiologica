"""
Pipeline KinePose (Iteración 1): un solo punto de entrada para procesar una sesión.

    procesar_sesion(ruta_video, paciente_id, ejercicio, fecha=None, raiz="resultados")

M1 validar y leer video -> (M2: en esta iteración se usa el cuadro RGB completo, sin máscara)
-> M3 MediaPipe Pose (backend detectado automáticamente) -> M4 confianza, continuidad, EMA
-> salidas reutilizables por sesión:

    resultados/<paciente_id>/<ejercicio>/<sesion_id>/
        series.csv          marcas de tiempo, banderas, ángulos (crudo / válido / EMA) y 33 landmarks
        series.npz          mismos datos en NumPy (para M5 / comparador)
        angulos.png         evolución angular (crudo vs EMA, cuadros descartados sombreados)
        video_anotado.mp4   esqueleto superpuesto y ángulos medidos
        calidad.json        calidad de detección, huecos, saltos, protocolo verificado / no verificable
        registro.json       parámetros, versiones de dependencias y modelo, huella del video
        resumen.txt         resumen legible
    resultados/<paciente_id>/sesiones.json   índice de sesiones del paciente

Privacidad: el paciente se identifica solo con un ID seudónimo; el nombre del archivo de video
(que puede contener nombres reales) no se copia a los registros: se guarda su huella SHA-256.
Este módulo no transmite datos a servicios externos.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

import config_kinepose as CFG
import m1_adquisicion as m1
import m2_segmentacion as m2
import m3_pose as m3
import m4_tracking as m4
import estabilizacion as stab
import catalogo
import deteccion_ejercicio as detej

NOMBRES_LM = [n.name.lower() for n in m3.L]
PUNTOS_CUERPO_COMPLETO = [0, 11, 12, 23, 24, 27, 28]     # nariz, hombros, caderas, tobillos


class ErrorKinePose(Exception):
    def __init__(self, codigo: str, mensaje: str):
        super().__init__(mensaje)
        self.codigo = codigo


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def _limpiar_nan(o):
    """json no admite NaN: se reemplaza por null."""
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, dict):
        return {k: _limpiar_nan(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_limpiar_nan(v) for v in o]
    return o


def _guardar_json(ruta, obj):
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(_limpiar_nan(json.loads(json.dumps(obj, default=_json_default))), f,
                  indent=2, ensure_ascii=False)


def ruta_ffmpeg() -> str | None:
    """ffmpeg del sistema o, si no hay, el binario portátil del paquete imageio-ffmpeg (opcional).
    Se usa solo para re-codificar el video anotado a H.264 (reproducible en navegadores)."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def versiones_entorno() -> dict:
    v = {"python": sys.version.split()[0], "plataforma": platform.platform(), "opencv": cv2.__version__,
         "numpy": np.__version__}
    for mod in ("mediapipe", "scipy", "matplotlib", "PIL"):
        try:
            v[mod] = __import__(mod).__version__
        except Exception as e:                     # se registra, no se oculta
            v[mod] = f"no disponible ({type(e).__name__})"
    v["ffmpeg"] = os.path.basename(ruta_ffmpeg() or "") or "no disponible (video anotado en mp4v)"
    return v


# ---------------------------------------------------------------------------
# M3 auxiliar: orientación automática para ejercicios acostados
# ---------------------------------------------------------------------------
def elegir_orientacion(ruta: str, claves, n_muestras: int, lado_mayor: int, ruta_modelo: str,
                       margen: float = 0.0) -> tuple:
    """MediaPipe está entrenado mayoritariamente con personas de pie. Para ejercicios en decúbito
    se prueban las rotaciones 0°, 90° horario y 90° antihorario sobre cuadros repartidos en el video
    y se elige la que da mayor visibilidad media de los puntos del ejercicio. Decisión interna."""
    info = m1.cargar_video(ruta)
    idx = np.linspace(0, max(info["n_cuadros"] - 1, 0), n_muestras).astype(int)
    cuadros = []
    cap = cv2.VideoCapture(ruta)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            if max(f.shape[:2]) > lado_mayor:
                s = lado_mayor / max(f.shape[:2])
                f = cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            cuadros.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    pts = [int(m3.LADO[s][k]) for s in m3.LADO for k in claves]
    puntajes = {}
    for rot in (None, "cw", "ccw"):
        with m3.EstimadorPose(modo_video=False, ruta_modelo_tasks=ruta_modelo) as est:
            vis = []
            for f in cuadros:
                lm, _, _ = est.procesar(np.ascontiguousarray(m3._rotar(f, rot)))
                vis.append(np.nan_to_num(lm[pts, 3], nan=0.0).mean())
        puntajes[str(rot)] = float(np.mean(vis)) if vis else 0.0
    mejor = max(puntajes, key=puntajes.get)
    # [Iteración 6] con «detección automática» solo se rota si la mejora es clara: en un video de pie las
    # tres orientaciones pueden puntuar casi igual (0,763 vs 0,769) y rotar sin necesidad desordena las vistas.
    if mejor != "None" and puntajes[mejor] - puntajes["None"] < margen:
        mejor = "None"
    return (None if mejor == "None" else mejor), puntajes


# ---------------------------------------------------------------------------
# Registro de sesiones por paciente
# ---------------------------------------------------------------------------
def _registrar_sesion(raiz: str, paciente_id: str, entrada: dict) -> list[str]:
    """Actualiza resultados/<paciente>/sesiones.json. Devuelve advertencias (p. ej. video duplicado)."""
    ruta = os.path.join(raiz, paciente_id, "sesiones.json")
    sesiones = []
    if os.path.exists(ruta):
        with open(ruta, encoding="utf-8") as f:
            sesiones = json.load(f)
    avisos = [f"El mismo archivo de video ya está registrado como la sesión '{s['sesion_id']}' "
              f"({s['ejercicio']}, {s['fecha']}): comparar ambas no tiene sentido clínico."
              for s in sesiones if s["video_sha256"] == entrada["video_sha256"] and s["sesion_id"] != entrada["sesion_id"]]
    sesiones = [s for s in sesiones if s["sesion_id"] != entrada["sesion_id"]] + [entrada]
    sesiones.sort(key=lambda s: (s["fecha"], s["sesion_id"]))
    _guardar_json(ruta, sesiones)
    return avisos


# ---------------------------------------------------------------------------
# Visualización
# ---------------------------------------------------------------------------
TEAL, GRIS, NARANJA, ROJO = (196, 196, 77), (150, 150, 150), (11, 158, 245), (60, 60, 230)   # BGR


def _graficar(ruta, t_s, crudos, validos, emas, nombres, detectado, descartado, reps, principal, titulo):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(crudos)
    fig, axs = plt.subplots(n, 1, figsize=(11, 2.6 * n + 0.6), sharex=True, squeeze=False)
    for ax, k in zip(axs[:, 0], crudos):
        for a, b in m4._runs(~detectado):
            ax.axvspan(t_s[a], t_s[b], color="#ef4444", alpha=.15, lw=0)
        for a, b in m4._runs(np.isnan(validos[k]) & detectado):
            ax.axvspan(t_s[a], t_s[b], color="#f59e0b", alpha=.15, lw=0)
        if k == principal:
            for j, r in enumerate(reps):
                ax.axvspan(t_s[r["inicio"]], t_s[r["fin"]], color="#2563eb", alpha=.07 if j % 2 else .13, lw=0)
        ax.plot(t_s, crudos[k], ".", ms=2.5, color="#9ca3af", label="crudo (MediaPipe)")
        ax.plot(t_s, emas[k], color="#0e7490", lw=1.8, label="válido + EMA")
        ax.set_ylabel("°")
        ax.set_title(nombres[k] + ("  (principal)" if k == principal else ""), fontsize=10, loc="left")
        ax.grid(alpha=.3)
    axs[0, 0].plot([], [], color="#ef4444", alpha=.4, lw=6, label="sin persona detectada")
    axs[0, 0].plot([], [], color="#f59e0b", alpha=.4, lw=6, label="medición descartada")
    axs[0, 0].legend(fontsize=8, loc="upper right", ncol=4)
    axs[-1, 0].set_xlabel("tiempo (s)")
    fig.suptitle(titulo, fontsize=11)
    fig.text(0.01, 0.005, CFG.AVISO_CLINICO, fontsize=7, color="#555")
    plt.tight_layout(rect=(0, 0.02, 1, 1))
    plt.savefig(ruta, dpi=110)
    plt.close(fig)


def _renderizar_video(ruta_video, ruta_salida, paso, lado_mayor, rotacion, idx_cuadros, lm, valid,
                      estado, emas, vertices, nombres, fps_salida, titulo, rois=None, estab=None):
    """Segunda pasada sobre el video original: dibuja el esqueleto (puntos confiables en color,
    puntos de baja confianza en gris) y los ángulos medidos. Si hay ffmpeg, se re-codifica a
    H.264 para que el navegador lo pueda reproducir (paso necesario para la interfaz web)."""
    from PIL import Image, ImageDraw
    from m3_visualizacion import _fuente
    f_t, f_v = _fuente(20, True), _fuente(18)
    pos = {int(c): k for k, c in enumerate(idx_cuadros)}
    tmp_dir = tempfile.mkdtemp(prefix="kinepose_")
    tmp = os.path.join(tmp_dir, "anotado_mp4v.mp4")
    vw = None
    for i, t_ms, rgb in m1.iterar_cuadros(ruta_video, paso, lado_mayor):
        k = pos.get(i)
        if k is None:
            continue
        rgb = stab.aplicar(rgb, (estab or {}).get(i))
        img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        H, W = img.shape[:2]
        lineas = [f"{nombres[n]}: {emas[n][k]:.0f}°" if np.isfinite(emas[n][k]) else f"{nombres[n]}: --"
                  for n in emas]
        h_b = 2 * ((12 + 24 * len(lineas)) // 2)        # alto par (requisito de yuv420p)
        if vw is None:
            vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps_salida, (W, H + 64 + h_b))
        p, v = lm[k], valid[k]
        if rois is not None and np.isfinite(rois[k, 0]):     # diagnóstico: región entregada a MediaPipe
            x, y, w, h = rois[k].astype(int)
            cv2.rectangle(img, (x, y), (x + w - 1, y + h - 1), (170, 170, 170), 1, cv2.LINE_AA)
        if np.isfinite(p[0, 0]):
            for a, b in m3.CONEXIONES:
                if v[a] and v[b]:
                    cv2.line(img, tuple(map(int, p[a, :2])), tuple(map(int, p[b, :2])), TEAL, 3, cv2.LINE_AA)
            for j in range(33):
                if not np.isfinite(p[j, 0]):
                    continue
                c = tuple(map(int, p[j, :2]))
                if v[j]:
                    cv2.circle(img, c, 5, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(img, c, 5, TEAL, 2, cv2.LINE_AA)
                else:
                    cv2.circle(img, c, 3, GRIS, 1, cv2.LINE_AA)
        lienzo = np.full((H + 64 + h_b, W, 3), (26, 22, 13), np.uint8)
        lienzo[64:64 + H] = img
        pil = Image.fromarray(cv2.cvtColor(lienzo, cv2.COLOR_BGR2RGB))
        d = ImageDraw.Draw(pil)
        # etiquetas de ángulo junto al vértice
        for nom, vert in vertices.items():
            val = emas[nom][k]
            if np.isfinite(val) and all(v[j] for j in vert):
                x, y = p[list(vert), :2].mean(axis=0)
                y += 64
                d.rounded_rectangle([x + 10, y - 14, x + 66, y + 14], 6, fill=(0, 0, 0))
                d.text((x + 38, y), f"{val:.0f}°", font=f_v, fill=(245, 158, 11), anchor="mm")
        # banda superior: estado de la medición
        e, col = estado[k]
        d.text((12, 8), f"KinePose · {titulo} · {t_ms / 1000:5.1f} s", font=f_t, fill=(232, 240, 242))
        d.text((12, 36), e, font=f_v, fill=col)
        # banda inferior: valores
        for j, txt in enumerate(lineas):
            d.text((12, 64 + H + 6 + 24 * j), txt, font=f_v, fill=(232, 240, 242))
        vw.write(cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR))
    if vw is not None:
        vw.release()
    codec = "mp4v (OpenCV)"
    ffmpeg = ruta_ffmpeg()
    if ffmpeg:
        r = subprocess.run([ffmpeg, "-v", "error", "-y", "-i", tmp, "-c:v", "libx264", "-preset", "veryfast",
                            "-crf", "23", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", ruta_salida],
                           capture_output=True, text=True)
        if r.returncode == 0:
            codec = "H.264 (ffmpeg)"
        else:
            shutil.copyfile(tmp, ruta_salida)
    else:
        shutil.copyfile(tmp, ruta_salida)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return codec


# ---------------------------------------------------------------------------
# M1 -> M2 -> M3: estimación de landmarks cuadro a cuadro (compartida con la evaluación de la Iteración 2)
# ---------------------------------------------------------------------------
ARTIC_SEG = (0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)   # nariz, hombros, codos, muñecas, caderas, rodillas, tobillos


def _leer_cuadros(ruta_video, indices, lado_mayor, estab=None):
    """Lee cuadros puntuales (índice de decodificación) con la misma orientación, escala y
    estabilización que el análisis."""
    cap = m3.abrir_video(ruta_video)
    out = {}
    try:
        for i in sorted(set(int(x) for x in indices)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ok, fr = cap.read()
            if not ok:
                continue
            if lado_mayor and max(fr.shape[:2]) > lado_mayor:
                e = lado_mayor / max(fr.shape[:2])
                fr = cv2.resize(fr, None, fx=e, fy=e, interpolation=cv2.INTER_AREA)
            out[i] = stab.aplicar(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), (estab or {}).get(i))
    finally:
        cap.release()
    return out


def vista_segmentacion(ruta_video, ruta_png, idx, t_s, lm, detectado, rotacion, lado_mayor, vis_min=0.5, n=4,
                       estab=None):
    """[Iteración 5] RF2 / R_SegmentacionActualizada / GUI3: muestra qué hace M2 en modo AUTOMÁTICO
    (umbral de Otsu + apertura/cierre + componente principal + relleno de huecos), sin ningún parámetro
    para el kinesiólogo. Es una vista de control de calidad: según la evaluación de la Iteración 2 la pose
    se estima sobre la imagen completa, no sobre la máscara.
    Métrica sin verdad de terreno: % de articulaciones detectadas por MediaPipe que caen dentro de la máscara
    (si la máscara 'pierde' brazos o piernas, este valor baja)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cand = np.flatnonzero(detectado) if detectado.any() else np.arange(len(idx))
    if not len(cand):
        return None
    ks = sorted(set(int(cand[int(round(q * (len(cand) - 1)))]) for q in np.linspace(0.1, 0.9, n)))
    cuadros = _leer_cuadros(ruta_video, [idx[k] for k in ks], lado_mayor, estab)
    filas, res = [], []
    for k in ks:
        rgb = cuadros.get(int(idx[k]))
        if rgb is None:
            continue
        gris = m2.convertir_espacio_color(rgb)
        cruda, umbral = m2.aplicar_binarizacion(gris, None, True)
        mask, bbox, met = m2.segmentar_sujeto(rgb, None, devolver_metricas=True)
        # articulaciones visibles dentro de la máscara (tolerancia: máscara dilatada 2 % del alto)
        H, W = mask.shape[:2]
        tol = max(3, int(0.02 * H)) | 1
        dil = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tol, tol)))
        pts = lm[k][list(ARTIC_SEG)]
        ok = np.isfinite(pts[:, 0]) & (np.nan_to_num(pts[:, 3]) >= vis_min)
        ok &= (pts[:, 0] >= 0) & (pts[:, 0] < W) & (pts[:, 1] >= 0) & (pts[:, 1] < H)
        dentro = [bool(dil[int(y), int(x)]) for x, y in pts[ok, :2]]
        cob = 100.0 * np.mean(dentro) if dentro else float("nan")
        # [It6] precisión aproximada: % de la máscara dentro del rectángulo de la persona (puntos de MediaPipe
        # con un margen de 15 % de su alto). Baja cuando la máscara se «derrama» al fondo.
        todos = lm[k][np.isfinite(lm[k][:, 0]) & (np.nan_to_num(lm[k][:, 3]) >= vis_min), :2]
        prec = float("nan")
        if len(todos) >= 5 and mask.any():
            x0, y0 = todos.min(axis=0); x1, y1 = todos.max(axis=0)
            mg = 0.15 * max(y1 - y0, x1 - x0)
            caja = np.zeros_like(mask, bool)
            caja[max(0, int(y0 - mg)):int(y1 + mg) + 1, max(0, int(x0 - mg)):int(x1 + mg) + 1] = True
            prec = 100.0 * float((mask.astype(bool) & caja).sum()) / float(mask.astype(bool).sum())
        r = {"t_s": round(float(t_s[k]), 2), "umbral_otsu": int(umbral), "area_sujeto_pct": round(met["area_sujeto_pct"], 1),
             "ruido_fondo_pct": round(met["ruido_fondo_pct"], 1), "toca_borde": bool(met.get("toca_borde", False)),
             "articulaciones_en_mascara_pct": None if not np.isfinite(cob) else round(cob, 0),
             "articulaciones_evaluadas": int(ok.sum()),
             "mascara_en_persona_pct": None if not np.isfinite(prec) else round(prec, 0)}
        res.append(r)
        sup = m2.dibujar_resultado(rgb, mask, bbox)
        for x, y in pts[ok, :2]:
            cv2.circle(sup, (int(x), int(y)), max(3, H // 120), (255, 255, 255), -1)
        filas.append([m3._rotar(im, rotacion) for im in (rgb, np.dstack([cruda] * 3), sup)] + [r])
    if not filas:
        return None
    asp = filas[0][0].shape[0] / filas[0][0].shape[1]          # alto/ancho de la imagen mostrada
    ancho_col = 3.2 if asp >= 1 else 3.6
    fig, axs = plt.subplots(3, len(filas), figsize=(ancho_col * len(filas) + 0.6, 3 * ancho_col * asp + 1.6),
                            squeeze=False)
    tit = ["Original", "Otsu (sin limpiar)", "Máscara + ROI\n(puntos: MediaPipe)"]
    for j, (a, b, c, r) in enumerate(filas):
        for i, im in enumerate((a, b, c)):
            ax = axs[i, j]
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(tit[i], fontsize=9.5)
        cob = r["articulaciones_en_mascara_pct"]
        axs[0, j].set_title(f"t = {r['t_s']:.1f} s · umbral {r['umbral_otsu']}", fontsize=9.5)
        pr = r["mascara_en_persona_pct"]
        axs[2, j].set_xlabel(f"sujeto {r['area_sujeto_pct']:.0f} % · ruido {r['ruido_fondo_pct']:.1f} %\n"
                             f"articulaciones en máscara: {'--' if cob is None else f'{cob:.0f} %'}\n"
                             f"máscara sobre la persona: {'--' if pr is None else f'{pr:.0f} %'}", fontsize=9)
    fig.suptitle("M2 · segmentación automática (Otsu + morfología) — vista de control, la pose usa la imagen completa",
                 fontsize=10.5)
    fig.tight_layout()
    fig.savefig(ruta_png, dpi=80)
    plt.close(fig)
    med = lambda k: (float(np.nanmedian([np.nan if r[k] is None else r[k] for r in res])) if res else None)
    return {"metodo": "Otsu automático + apertura/cierre + componente principal + relleno de huecos (M2)",
            "uso": "Solo visualización y control de calidad: la pose se estima sobre la imagen completa "
                   "(decisión respaldada por la evaluación de la Iteración 2).",
            "cuadros": res, "area_sujeto_pct_mediana": med("area_sujeto_pct"),
            "ruido_fondo_pct_mediana": med("ruido_fondo_pct"),
            "articulaciones_en_mascara_pct_mediana": med("articulaciones_en_mascara_pct"),
            "mascara_en_persona_pct_mediana": med("mascara_en_persona_pct")}


def estimar_landmarks(ruta_video: str, info: dict, paso: int, rotacion, P: dict, ruta_modelo: str,
                      estrategia: str = "rgb_completo", modo_video: bool = True, max_segundos=None,
                      progreso=None, log=print, estab=None) -> dict:
    """Recorre el video y devuelve los landmarks (T,33,4) en coordenadas del cuadro completo
    (del cuadro estabilizado si `estab` trae matrices de corrección).
    `estrategia` decide qué imagen recibe MediaPipe (ver m2_segmentacion.EntradaM3)."""
    est = m3.EstimadorPose(modo_video=modo_video, complejidad=P["modelo_complejidad"],
                           min_deteccion=P["min_confianza_deteccion"], min_seguimiento=P["min_confianza_seguimiento"],
                           min_presencia=P["min_presencia"], ruta_modelo_tasks=ruta_modelo)
    log(f"[M3] {est.descripcion()} · entrada: {estrategia}")
    entrada = m2.EntradaM3(estrategia, **P.get("roi_pose", {}))
    indices, t_ms_l, lms, rois, desp, calidad_img = [], [], [], [], [], []
    prev_g, tam = None, None
    n_esperado = int(info["n_cuadros"] / paso) + 1
    t_cpu = 0.0
    for i, t_ms, rgb in m1.iterar_cuadros(ruta_video, paso, P["lado_mayor_max_px"]):
        if max_segundos and t_ms / 1000 > max_segundos:
            break
        rgb = stab.aplicar(rgb, (estab or {}).get(i))
        H, W = rgb.shape[:2]
        tam = (W, H)
        t0 = time.perf_counter()
        img, (x0, y0), roi = entrada.preparar(rgb)
        h_, w_ = img.shape[:2]
        sub = np.ascontiguousarray(m3._rotar(img, rotacion))
        lm, _, _ = est.procesar(sub, t_ms)
        if np.isfinite(lm[0, 0]):
            if rotacion:
                lm[:, :2] = m3._desrotar_puntos(lm[:, :2], rotacion, w_, h_)
            lm[:, 0] += x0
            lm[:, 1] += y0
        entrada.actualizar(lm, W, H)
        t_cpu += time.perf_counter() - t0
        indices.append(i); t_ms_l.append(t_ms); lms.append(lm)
        rois.append(roi if roi is not None else (np.nan,) * 4)
        # cámara fija: desplazamiento global entre cuadros (correlación de fase, imagen reducida)
        g = np.float32(cv2.cvtColor(cv2.resize(rgb, (320, int(H * 320 / W))), cv2.COLOR_RGB2GRAY))
        if prev_g is not None:
            (dx, dy), _ = cv2.phaseCorrelate(prev_g, g, cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F))
            desp.append(np.hypot(dx, dy) / 320 * 100)
        prev_g = g
        if len(indices) % 15 == 1:
            calidad_img.append(m1.medir_calidad_imagen(rgb))
        if progreso and len(indices) % 30 == 0:
            progreso(min(0.95, len(indices) / n_esperado))
    desc = est.descripcion()
    est.close()
    desc["entrada_m3"] = estrategia
    return {"indices": indices, "t_ms": t_ms_l, "lms": lms, "rois": np.array(rois, float).reshape(-1, 4),
            "desp": desp, "calidad_img": calidad_img, "tam": tam, "estimador": desc,
            "ms_por_cuadro": 1000 * t_cpu / max(len(indices), 1)}


# ---------------------------------------------------------------------------
# M4: de landmarks a series angulares validadas (compartida con la evaluación de la Iteración 2)
# ---------------------------------------------------------------------------
def analizar_series(lm: np.ndarray, t_s: np.ndarray, tam, ej: dict, P: dict) -> dict:
    T = len(lm)
    claves = sorted({k for a in ej["angulos"] for k in CFG.DEF_ANGULOS[a]["puntos"]})
    valid = m4.validar_confianza_articular(lm, P["visibilidad_min"], tam)
    cont = m4.verificar_continuidad_temporal(lm, valid, t_s, P["salto_centro_max_torsos_s"])
    detectado, salto = cont["detectado"], cont["salto"]

    lm_conf = lm.copy()
    lm_conf[..., 3] = np.where(valid, lm[..., 3], 0.0)     # copia para elegir lado: puntos no confiables = 0
    if ej["lateralidad"] == "bilateral":
        lados = ["izq", "der"]
    else:
        lados = [m3.lado_mas_visible_puntos(lm_conf, claves)]

    # Regla de proporciones anatómicas: solo es válida si los segmentos se mueven en el plano de la
    # imagen (vista lateral = plano sagital). En vista frontal, un antebrazo que apunta a la cámara se
    # acorta en 2D sin que la medición sea errónea (escorzo); en la prueba con el video del aro esta
    # regla descartaba justamente los cuadros de máximo movimiento, así que allí no se aplica.
    # Se evalúa por lado: un problema en el brazo izquierdo no invalida el derecho.
    usar_proporciones = ej["vista"] == "lateral"
    prop_ok_lado = {lado: np.ones(T, bool) for lado in lados}
    if usar_proporciones:
        for seg in ej.get("segmentos", []):
            for lado in lados:
                par = CFG.PARES_SEGMENTOS[seg][lado]
                prop_ok_lado[lado] &= m4.validar_proporciones(lm, valid, [par], P["tolerancia_proporcion_segmentos"])
    prop_ok = np.all(list(prop_ok_lado.values()), axis=0)

    crudos, validos, emas, nombres, vertices, motivos = {}, {}, {}, {}, {}, {}
    lm_sin_umbral = lm.copy()
    lm_sin_umbral[..., 3] = np.where(np.isfinite(lm[..., 0]), 1.0, 0.0)
    for a in ej["angulos"]:
        d = CFG.DEF_ANGULOS[a]
        for lado in lados:
            k = a if len(lados) == 1 else f"{a}_{lado}"
            crudo = m3.angulo_clinico(lm_sin_umbral, d, lado, vis_min=0.5)    # todo lo que entregó MediaPipe
            conf = m3.angulo_clinico(lm_conf, d, lado, vis_min=P["visibilidad_min"])
            v = conf.copy()
            v[salto | ~prop_ok_lado[lado]] = np.nan
            salto_ang = m4.verificar_continuidad_angular(v, t_s, P["salto_angulo_max_grados_s"])
            v[salto_ang] = np.nan
            crudos[k], validos[k] = crudo, v
            emas[k] = m4.suavizar_trayectorias_ema(v, t_s, P["ema_tau_s"], P["hueco_max_s"])
            nombres[k] = d["nombre"] + ("" if len(lados) == 1 else f" ({'izq.' if lado == 'izq' else 'der.'})")
            # dónde se rotula el ángulo: vértice (3 puntos) o punto medio del segmento (inclinación)
            vertices[k] = tuple(int(m3.LADO[lado][p]) for p in (d["puntos"][1:2] if len(d["puntos"]) == 3 else d["puntos"]))
            motivos[k] = {
                "sin_persona": int((~detectado).sum()),
                "baja_confianza_o_fuera_de_imagen": int((detectado & np.isnan(conf)).sum()),
                "salto_del_cuerpo": int((np.isfinite(conf) & salto).sum()),
                "proporcion_anatomica": int((np.isfinite(conf) & ~salto & ~prop_ok_lado[lado]).sum()),
                "salto_angular": int(salto_ang.sum()),
            }

    # principal: en bilateral, el lado con más datos válidos
    cand = [k for k in validos if k == ej["principal"] or k.startswith(ej["principal"] + "_")]
    principal = max(cand, key=lambda k: np.isfinite(validos[k]).sum())
    return {"valid": valid, "cont": cont, "detectado": detectado, "salto": salto, "lados": lados,
            "prop_ok": prop_ok, "prop_ok_lado": prop_ok_lado, "usar_proporciones": usar_proporciones,
            "crudos": crudos, "validos": validos, "emas": emas, "nombres": nombres, "vertices": vertices,
            "motivos": motivos, "principal": principal}


# ---------------------------------------------------------------------------
# Pipeline principal
# ---------------------------------------------------------------------------
def procesar_sesion(ruta_video: str, paciente_id: str, ejercicio: str, fecha: str | None = None,
                    raiz: str = "resultados", generar_video: bool = True, max_segundos: float | None = None,
                    progreso=None, log=print, confirmaciones: dict | None = None, origen: str = "kinesiologo",
                    captura: str = "archivo", estabilizar: str = "auto") -> dict:
    """confirmaciones: condiciones del protocolo declaradas por quien carga el video (lista de verificación
    de la interfaz), p. ej. {"distancia_2_5m": True, "lente_estandar": False}. Se registran como DECLARADAS,
    nunca como verificadas. origen: "kinesiologo" (consulta) o "paciente" (video enviado desde el hogar).
    estabilizar: "auto" (solo si M1 mide una cámara movida), "siempre" o "no" (Iteración 6).
    captura: "archivo" (video cargado) o "camara" (grabado en el navegador). Ambos siguen exactamente el mismo
    camino; solo cambia el contenedor de entrada (WebM se convierte a MP4 en M1)."""
    t_inicio = time.time()
    P = CFG.PARAMETROS
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", paciente_id or ""):
        raise ErrorKinePose("ID_PACIENTE", "Use un identificador seudónimo (letras, números, - o _), "
                                          "no el nombre del paciente.")
    # [Iteración 6] catálogo editable (base + genéricos + creados por el kinesiólogo) y modo «auto»
    auto = ejercicio == "auto"
    if auto:
        ej = detej.EJ_TODAS
    else:
        try:
            ej = catalogo.obtener(raiz, ejercicio)
        except KeyError:
            raise ErrorKinePose("EJERCICIO", f"Ejercicio desconocido: {ejercicio}. "
                                             f"Opciones: {sorted(catalogo.todos(raiz))} o 'auto'.")
    fecha = fecha or dt.date.today().isoformat()
    try:
        fecha = dt.date.fromisoformat(fecha).isoformat()
    except ValueError:
        raise ErrorKinePose("FECHA", f"Fecha inválida '{fecha}'. Use el formato AAAA-MM-DD.")

    # ------------------------- M1 -------------------------
    if not os.path.exists(ruta_video):
        raise ErrorKinePose("NO_EXISTE", f"No existe el archivo: {ruta_video}")
    sha = m1.huella_archivo(ruta_video)              # huella del archivo recibido (antes de convertirlo)
    ruta_recibida = os.path.abspath(ruta_video)       # para poder reprocesar (p. ej. al cambiar el ejercicio)
    bytes_original = os.path.getsize(ruta_video)
    ext_original = os.path.splitext(ruta_video)[1].lower()
    try:
        ruta_video = m1.preparar_contenedor(ruta_video, log, forzar=(captura == "camara"))
    except ValueError as e:
        raise ErrorKinePose("CONVERSION", str(e))
    val = m1.validar_video(ruta_video)
    if not val["valido"]:
        raise ErrorKinePose(val["codigo"], val["mensaje"])
    info = val["info"]
    sesion_id = f"{fecha.replace('-', '')}_{ejercicio}_{sha[:8]}"
    carpeta = os.path.join(raiz, paciente_id, ejercicio, sesion_id)
    paso = max(1, int(round(info["fps"] / P["fps_analisis_max"])))
    fps_an = info["fps"] / paso
    log(f"[M1] {paciente_id}/{'(ejercicio por detectar)' if auto else sesion_id}: {info['ancho']}x{info['alto']} {info['fps']:.2f} fps "
        f"{info['duracion_s']:.1f} s -> análisis cada {paso} cuadro(s) ({fps_an:.1f} fps)")

    # ------------------- Estabilización 2D (Iteración 6, entre M1 y M3) -------------------
    p95_original = stab.medir_movimiento(ruta_video, paso) if estabilizar != "no" else float("nan")
    info_estab = {"modo": estabilizar, "p95_original_pct": round(p95_original, 3), "aplicada": False,
                  "umbral_pct": P["camara_fija_p95_pct"]}
    estab = None
    if stab.decidir(estabilizar, p95_original, P["camara_fija_p95_pct"]):
        r_stab = stab.calcular(ruta_video, paso, P["lado_mayor_max_px"], max_segundos=max_segundos)
        if r_stab["aplicada"]:
            estab = r_stab.pop("matrices")
            info_estab.update(r_stab)
            log(f"[M1] cámara movida (p95 {p95_original:.2f} % del ancho): estabilización 2D aplicada "
                f"(rotación máx. {r_stab['rotacion_max_deg']:.1f}°, traslación máx. {r_stab['traslacion_max_px']:.0f} px)")

    # ------------------------- M3: backend y orientación -------------------------
    ruta_modelo = P["ruta_modelo_tasks"]
    if not os.path.isabs(ruta_modelo):
        ruta_modelo = os.path.join(os.path.dirname(os.path.abspath(__file__)), ruta_modelo)
    claves = sorted({k for a in ej["angulos"] for k in CFG.DEF_ANGULOS[a]["puntos"]})
    rotacion, puntajes_rot = None, None
    if ej["posicion"] == "decubito" or auto:     # en «auto» no se sabe si la persona está acostada
        rotacion, puntajes_rot = elegir_orientacion(ruta_video, claves, P["muestras_orientacion"],
                                                    P["lado_mayor_max_px"], ruta_modelo,
                                                    margen=0.05 if auto else 0.0)
        log(f"[M3] orientación elegida automáticamente: {rotacion or 'sin rotar'} {puntajes_rot}")

    estrategia = P["entrada_m3"]
    r_est = estimar_landmarks(ruta_video, info, paso, rotacion, P, ruta_modelo, estrategia,
                              max_segundos=max_segundos, progreso=progreso, log=log, estab=estab)
    est_desc = r_est["estimador"]
    indices, t_ms_l, lms, desp, calidad_img, tam = (r_est[k] for k in
                                                     ("indices", "t_ms", "lms", "desp", "calidad_img", "tam"))
    if not lms:
        raise ErrorKinePose("SIN_CUADROS", "No se pudo leer ningún cuadro del video.")
    # Archivo truncado o dañado: el contenedor declara más cuadros de los que se pueden decodificar
    leidos = (indices[-1] + 1) / max(info["n_cuadros"], 1)
    dur_leida = (t_ms_l[-1] - t_ms_l[0]) / 1000.0
    if not max_segundos and dur_leida < m1.PROTOCOLO["duracion_min_s"]:
        if info["duracion_s"] < m1.PROTOCOLO["duracion_min_s"] + 0.5:
            raise ErrorKinePose("VIDEO_CORTO", f"El video dura solo {dur_leida:.1f} s: se necesitan al menos "
                                f"{m1.PROTOCOLO['duracion_min_s']:.0f} s con el ejercicio completo. Grabe de nuevo.")
        raise ErrorKinePose("VIDEO_INCOMPLETO", f"Solo se pudieron decodificar {dur_leida:.1f} s de "
                            f"{info['duracion_s']:.1f} s declarados: el archivo parece dañado o incompleto.")
    # [Iteración 5] sin persona en el video: no se crea una sesión vacía en el historial
    con_persona = float(np.mean([np.isfinite(x[0, 0]) for x in lms]))
    if con_persona < CFG.PARAMETROS.get("persona_min_pct", 5) / 100:
        raise ErrorKinePose("SIN_PERSONA", f"MediaPipe no detectó a una persona ({con_persona * 100:.0f} % de los "
                            "cuadros). Revise que el cuerpo completo esté frente a la cámara y con buena luz.")
    if not auto:
        os.makedirs(carpeta, exist_ok=True)

    idx = np.array(indices)
    t_s = np.array(t_ms_l) / 1000.0
    lm = np.stack(lms)
    T = len(lm)
    # [Iteración 6] intercambios izquierda/derecha y colapsos de tobillo (portado de dev-hito-3)
    lm, stats_lr = m4.corregir_intercambio_piernas(lm, fps=fps_an)
    if any(stats_lr.values()):
        log(f"[M4] corrección izquierda/derecha: {stats_lr}")

    # [Iteración 6] detección automática del ejercicio (sugerencia que el kinesiólogo confirma)
    deteccion = None
    if auto:
        an_todas = analizar_series(lm, t_s, tam, detej.EJ_TODAS, P)
        deteccion = detej.detectar(an_todas, lm)
        ejercicio = catalogo.elegir_para_deteccion(raiz, deteccion["principal"], deteccion["postura"],
                                                   deteccion["plano"], deteccion.get("patron"))
        ej = catalogo.obtener(raiz, ejercicio)
        deteccion.update({"ejercicio": ejercicio, "ejercicio_nombre": ej["nombre"], "confirmado": False})
        sesion_id = f"{fecha.replace('-', '')}_{ejercicio}_{sha[:8]}"
        carpeta = os.path.join(raiz, paciente_id, ejercicio, sesion_id)
        log(f"[M4] ejercicio detectado automáticamente: {ej['nombre']} ({deteccion['confianza_pct']} %) — "
            f"{deteccion['explicacion']}")
        os.makedirs(carpeta, exist_ok=True)

    # ------------------------- M4: confianza y continuidad -------------------------
    an = analizar_series(lm, t_s, tam, ej, P)
    (valid, cont, detectado, salto, lados, prop_ok, usar_proporciones, crudos, validos, emas, nombres,
     vertices, motivos, principal) = (an[k] for k in (
        "valid", "cont", "detectado", "salto", "lados", "prop_ok", "usar_proporciones", "crudos", "validos",
        "emas", "nombres", "vertices", "motivos", "principal"))
    reps = []
    if np.isfinite(emas[principal]).sum() >= 10:
        reps = m3.segmentar_repeticiones(emas[principal], fps_an, prom_min=P["rep_prominencia_min"],
                                         prom_rel=P["rep_prominencia_rel"], dist_min_s=P["dist_min_rep_s"],
                                         dur_min_s=P["dur_min_rep_s"], umbral_reposo=P["rep_umbral_reposo"],
                                         hueco_max_s=P["hueco_max_s"])
        for r in reps:       # una repetición que cruza un hueco largo no se considera confiable
            seg = validos[principal][r["inicio"]:r["fin"] + 1]
            r["validos_pct"] = float(np.isfinite(seg).mean() * 100)
            r["t_inicio_s"], r["t_fin_s"] = float(t_s[r["inicio"]]), float(t_s[r["fin"]])

    # ------------------------- Evidencia para el protocolo -------------------------
    # Cuerpo completo: las posiciones estimadas de cabeza, hombros, caderas y tobillos caen dentro de
    # la imagen y, de cada par, al menos un lado es confiable (en vista lateral el lado lejano queda
    # ocluido y es normal que tenga baja visibilidad).
    W_, H_ = tam
    pc = lm[:, PUNTOS_CUERPO_COMPLETO, :2]
    dentro = ((pc[..., 0] >= 0) & (pc[..., 0] < W_) & (pc[..., 1] >= 0) & (pc[..., 1] < H_)).all(axis=1)
    cuerpo = dentro & valid[:, 0] & np.all([valid[:, a] | valid[:, b] for a, b in ((11, 12), (23, 24), (27, 28))], axis=0)
    # tamaño del sujeto: lado mayor del rectángulo de puntos confiables / lado mayor del cuadro
    tam_suj = [max(np.ptp(lm[k, valid[k], 0]), np.ptp(lm[k, valid[k], 1])) / max(W_, H_)
               for k in range(T) if valid[k].sum() > 5]
    hombros = np.linalg.norm(lm[:, 11, :2] - lm[:, 12, :2], axis=1)
    ok_h = valid[:, [11, 12]].all(axis=1)
    razon = float(np.median(hombros[ok_h]) / cont["largo_tronco_px"]) if ok_h.any() and np.isfinite(cont["largo_tronco_px"]) else float("nan")
    p95_tras = float(np.percentile(desp, 95)) if desp else float("nan")
    if estab is not None:
        info_estab["p95_estabilizado_pct"] = round(p95_tras, 3)
    evid = {"fps_analisis": fps_an,
            # el protocolo juzga la cámara ORIGINAL (la estabilización no hace que la grabación cumpla)
            "camara_desp_p95_pct": p95_original if estab is not None else p95_tras,
            "cuerpo_completo_pct": float(cuerpo[detectado].mean() * 100) if detectado.any() else 0.0,
            "razon_hombros_tronco": razon,
            "tamano_sujeto_mediana": float(np.median(tam_suj)) if tam_suj else float("nan"),
            "tamano_sujeto_min": P["tamano_sujeto_min"],
            "vista_estimada": ("indeterminada" if not np.isfinite(razon) or ej["posicion"] == "decubito"
                               else "frontal" if razon > P["razon_hombros_tronco_frontal"] else "lateral"),
            "vista_esperada": ej["vista"] if ej["posicion"] != "decubito" else None,
            "brillo_mediana": float(np.median([c["brillo_medio"] for c in calidad_img])),
            "saturados_pct": float(np.median([c["saturados_pct"] for c in calidad_img])),
            "nitidez_mediana": float(np.median([c["nitidez"] for c in calidad_img]))}
    if ej["posicion"] == "decubito":
        evid.pop("vista_estimada")
    protocolo = m1.evaluar_protocolo(info, evid, dict(m1.PROTOCOLO, camara_fija_p95_pct=P["camara_fija_p95_pct"]))
    if estab is not None:
        for p in protocolo:
            if p["condicion"].startswith("Cámara fija"):
                p["detalle"] += (f" Se aplicó estabilización 2D: p95 tras corregir = {p95_tras:.2f} % del ancho.")
    confirmaciones = {k: bool(v) for k, v in (confirmaciones or {}).items()}
    for p in protocolo:      # lo no verificable puede quedar "declarado" por el usuario, sin afirmar que se cumplió
        clave = "distancia_2_5m" if "Distancia" in p["condicion"] else "lente_estandar" if "Lente" in p["condicion"] else None
        if clave and p["estado"] == "no_verificable" and clave in confirmaciones:
            p["estado"] = "declarado" if confirmaciones[clave] else "no_verificable"
            p["detalle"] += (" Declarado por el usuario al cargar el video (no verificado por el sistema)."
                             if confirmaciones[clave] else " El usuario NO lo confirmó al cargar el video.")

    # ------------------------- Calidad -------------------------
    angulos_q = {}
    for k in validos:
        vv = validos[k]
        ok = np.isfinite(vv)
        q = {"nombre": nombres[k], "validos_pct": float(ok.mean() * 100), "descartes": motivos[k],
             "jitter_crudo_deg": m4.medir_jitter(np.where(ok, crudos[k], np.nan)),
             "jitter_ema_deg": m4.medir_jitter(emas[k])}
        if ok.mean() >= 0.5:
            e = emas[k][np.isfinite(emas[k])]
            q.update({"min_deg": float(e.min()), "max_deg": float(e.max()), "rango_deg": float(e.max() - e.min()),
                      "p5_deg": float(np.percentile(e, 5)), "p95_deg": float(np.percentile(e, 95))})
        else:
            q["nota"] = "Menos de 50 % de cuadros válidos: no se informa rango de movimiento."
        angulos_q[k] = q

    avisos = []
    if detectado.mean() < 0.8:
        avisos.append(f"La persona se detectó solo en {detectado.mean() * 100:.0f} % de los cuadros analizados.")
    if salto.sum():
        avisos.append(f"{int(salto.sum())} cuadro(s) con salto brusco del esqueleto (posible cambio a otra "
                      f"persona o falso positivo): esas mediciones se descartaron.")
    for k, q in angulos_q.items():
        if q["validos_pct"] < 50:
            avisos.append(f"{q['nombre']}: solo {q['validos_pct']:.0f} % de mediciones válidas.")
    for p in protocolo:
        if p["estado"] == "no_cumple":
            avisos.append(f"Protocolo – {p['condicion']}: no cumple ({p['detalle']}).")
    if not max_segundos and leidos < 0.9:
        avisos.append(f"Solo se decodificó el {leidos * 100:.0f} % de los cuadros declarados: el archivo "
                      f"podría estar dañado o incompleto.")
    if max_segundos:
        avisos.append(f"Procesamiento parcial: solo los primeros {max_segundos:.0f} s (modo de prueba).")

    calidad = {
        "sesion_id": sesion_id, "cuadros_analizados": T, "fps_analisis": fps_an,
        "duracion_analizada_s": float(t_s[-1] - t_s[0]) if T > 1 else 0.0,
        "persona_detectada_pct": float(detectado.mean() * 100),
        "cuadros_con_salto": int(salto.sum()),
        "huecos_sin_deteccion": {"cantidad": len(cont["huecos"]),
                                 "max_s": max([h["duracion_s"] for h in cont["huecos"]], default=0.0),
                                 "detalle": cont["huecos"][:50]},
        "lado_analizado": lados if len(lados) > 1 else lados[0], "rotacion": rotacion,
        "regla_proporciones_aplicada": usar_proporciones,
        "angulo_principal": principal, "angulos": angulos_q,
        "repeticiones_experimental": reps,
        "protocolo": protocolo, "evidencia_imagen": evid, "advertencias": avisos,
        "estabilizacion": info_estab, "correccion_izq_der": stats_lr, "deteccion_ejercicio": deteccion,
        "aviso": CFG.AVISO_CLINICO, "protocolo_declarado": confirmaciones, "origen": origen,
        "captura": captura,
    }

    # ------------------------- Salidas -------------------------
    banderas = {"salto_cuerpo": salto, "proporcion_ok": prop_ok}
    cab, filas = m4.construir_series_temporales(idx, t_s, lm, valid, crudos, validos, emas, banderas, NOMBRES_LM)
    with open(os.path.join(carpeta, "series.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cab)
        w.writerows(filas)
    np.savez_compressed(os.path.join(carpeta, "series.npz"), indices=idx, t_s=t_s, landmarks=lm, valid=valid,
                        rois=r_est["rois"],
                        salto=salto, proporcion_ok=prop_ok, fps=fps_an, tam=np.array(tam),
                        **{f"crudo__{k}": v for k, v in crudos.items()},
                        **{f"valido__{k}": v for k, v in validos.items()},
                        **{f"ema__{k}": v for k, v in emas.items()})
    _graficar(os.path.join(carpeta, "angulos.png"), t_s, crudos, validos, emas, nombres, detectado,
              None, reps, principal, f"{paciente_id} · {ej['nombre']} · {fecha} · {sesion_id}")
    try:
        calidad["segmentacion_m2"] = vista_segmentacion(ruta_video, os.path.join(carpeta, "segmentacion.png"), idx, t_s,
                                                       lm, detectado, rotacion, P["lado_mayor_max_px"],
                                                       P["visibilidad_min"], estab=estab)
    except Exception as e:                        # una vista auxiliar no debe impedir guardar la sesión
        calidad["segmentacion_m2"] = None
        log(f"[M2] no se pudo generar la vista de segmentación: {e}")

    codec = None
    if generar_video:
        if progreso:
            progreso(0.96)
        estado = []
        for k in range(T):
            if not detectado[k]:
                estado.append(("Sin persona detectada: no se mide", (239, 68, 68)))
            elif salto[k]:
                estado.append(("Salto del esqueleto: medición descartada", (245, 158, 11)))
            elif all(np.isnan(validos[n][k]) for n in validos):
                estado.append(("Puntos de baja confianza: medición descartada", (245, 158, 11)))
            else:
                estado.append(("Medición válida (ángulos 2D, suavizado EMA)", (74, 222, 128)))
        codec = _renderizar_video(ruta_video, os.path.join(carpeta, "video_anotado.mp4"), paso,
                                  P["lado_mayor_max_px"], rotacion, idx, lm, valid, estado, emas, vertices,
                                  nombres, fps_an, ej["nombre"], rois=r_est["rois"], estab=estab)

    registro = {
        "version_pipeline": CFG.VERSION_PIPELINE, "procesado_en": dt.datetime.now().isoformat(timespec="seconds"),
        "tiempo_procesamiento_s": round(time.time() - t_inicio, 1),
        "paciente_id": paciente_id, "sesion_id": sesion_id, "fecha_sesion": fecha,
        "ejercicio": dict(ej, clave=ejercicio), "definicion_angulos": {a: CFG.DEF_ANGULOS[a] for a in ej["angulos"]},
        "video": {"sha256": sha, "bytes": bytes_original, "formato_recibido": ext_original,
                  "convertido_a_mp4": ext_original in m1.FORMATOS_A_CONVERTIR or captura == "camara",
                  "captura": captura,
                  "ancho": info["ancho"], "alto": info["alto"],
                  "fps": info["fps"], "n_cuadros": info["n_cuadros"], "duracion_s": info["duracion_s"],
                  "nota": "El nombre del archivo original no se registra (puede contener datos personales)."},
        "analisis": {"paso": paso, "fps": fps_an, "tam_px": tam, "rotacion": rotacion,
                     "puntajes_rotacion": puntajes_rot, "entrada_m3": estrategia,
                     "ms_por_cuadro_m2_m3": round(r_est["ms_por_cuadro"], 1)},
        "mediapipe": est_desc, "dependencias": versiones_entorno(),
        "parametros": P, "video_anotado_codec": codec, "origen": origen, "captura": captura,
        "ruta_entrada": ruta_recibida, "estabilizacion": estabilizar, "deteccion_ejercicio": deteccion,
    }
    _guardar_json(os.path.join(carpeta, "calidad.json"), calidad)
    _guardar_json(os.path.join(carpeta, "registro.json"), registro)
    avisos += _registrar_sesion(raiz, paciente_id, {
        "sesion_id": sesion_id, "fecha": fecha, "ejercicio": ejercicio, "video_sha256": sha,
        "carpeta": os.path.relpath(carpeta, os.path.join(raiz, paciente_id)).replace(os.sep, "/"),
        "angulo_principal": principal, "persona_detectada_pct": calidad["persona_detectada_pct"],
        "validos_principal_pct": angulos_q[principal]["validos_pct"],
        "rango_principal_deg": angulos_q[principal].get("rango_deg"), "version_pipeline": CFG.VERSION_PIPELINE,
        "repeticiones": len(reps), "origen": origen, "captura": captura,
        "rangos_deg": {k: q.get("rango_deg") for k, q in angulos_q.items()},
        "estabilizada": bool(info_estab.get("aplicada")),
        "deteccion": ({"confianza_pct": deteccion["confianza_pct"], "confirmado": False} if deteccion else None)})
    calidad["advertencias"] = avisos
    _guardar_json(os.path.join(carpeta, "calidad.json"), calidad)

    # resumen legible
    L_ = [f"KinePose · sesión {sesion_id}", f"Paciente (ID): {paciente_id} · Ejercicio: {ej['nombre']} · Fecha: {fecha}",
          f"Cuadros analizados: {T} a {fps_an:.1f} fps · persona detectada en {calidad['persona_detectada_pct']:.1f} %",
          f"Lado analizado: {calidad['lado_analizado']} · rotación: {rotacion or 'ninguna'}", "", "Ángulos (convención clínica 2D):"]
    for k, q in angulos_q.items():
        rng = (f"min {q['min_deg']:.0f}° · máx {q['max_deg']:.0f}° · rango {q['rango_deg']:.0f}°" if "rango_deg" in q
               else q.get("nota", ""))
        L_.append(f"  - {q['nombre']}: válidos {q['validos_pct']:.0f} % · {rng} · "
                  f"jitter {q['jitter_crudo_deg']:.2f}° -> {q['jitter_ema_deg']:.2f}° con EMA")
    L_.append(f"\nRepeticiones detectadas (experimental, sobre {nombres[principal]}): {len(reps)}")
    for j, r in enumerate(reps):
        L_.append(f"  R{j + 1}: {r['t_inicio_s']:.1f}-{r['t_fin_s']:.1f} s · pico {r['angulo_pico']:.0f}° · "
                  f"ROM {r['rom']:.0f}° · válidos {r['validos_pct']:.0f} %"
                  + ("" if r["completa"] else " · incompleta") + (" · atípica" if r.get("atipica") else ""))
    if deteccion:
        L_.append(f"\nEjercicio detectado automáticamente ({deteccion['confianza_pct']} %): {ej['nombre']} — "
                  f"{deteccion['explicacion']} Debe confirmarlo el kinesiólogo.")
    if info_estab.get("aplicada"):
        L_.append(f"\nEstabilización 2D aplicada: movimiento de cámara p95 {info_estab['p95_original_pct']:.2f} % → "
                  f"{info_estab.get('p95_estabilizado_pct', float('nan')):.2f} % del ancho.")
    L_.append("\nProtocolo de captura:")
    for p in protocolo:
        L_.append(f"  [{p['estado']}] {p['condicion']} – {p['detalle']} ({p['fuente']})")
    sg = calidad.get("segmentacion_m2")
    if sg:
        cob = sg.get("articulaciones_en_mascara_pct_mediana")
        L_.append(f"\nSegmentación M2 (automática, solo control): sujeto {sg['area_sujeto_pct_mediana']:.0f} % del cuadro · "
                  f"ruido {sg['ruido_fondo_pct_mediana']:.1f} % · articulaciones dentro de la máscara "
                  f"{'--' if cob is None or cob != cob else f'{cob:.0f} %'} (mediana de {len(sg['cuadros'])} cuadros)")
    if avisos:
        L_.append("\nAdvertencias:")
        L_ += [f"  ! {a}" for a in avisos]
    L_.append("\n" + CFG.AVISO_CLINICO)
    with open(os.path.join(carpeta, "resumen.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(L_) + "\n")
    if progreso:
        progreso(1.0)
    log(f"[OK] {carpeta} ({registro['tiempo_procesamiento_s']} s)")
    return {"sesion_id": sesion_id, "carpeta": carpeta, "calidad": calidad, "registro": registro}
