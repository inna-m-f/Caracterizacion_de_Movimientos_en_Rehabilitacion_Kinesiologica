"""
M1 - Adquisición y carga de video (KinePose)

Funciones clave (según Documento de Análisis y Diseño, sección 5.1):
    cargar_video(filepath)              -> dict con metadatos o ValueError (R_VideoInvalido)
    verificar_protocolo_captura(info)   -> dict con el estado de cada condición del protocolo
    extraer_cuadros_rgb(filepath, ...)  -> generador de cuadros en los canales RGB (np.ndarray HxWx3, uint8)
"""
from __future__ import annotations

import os
import shutil
import subprocess

import cv2
import numpy as np

FORMATOS_VALIDOS = {".mp4", ".avi", ".mov"}
# [Iteración 5] contenedores que graba el navegador (MediaRecorder). OpenCV no siempre informa su duración ni
# su número de cuadros, así que se re-empaquetan a MP4/H.264 conservando las marcas de tiempo reales.
FORMATOS_A_CONVERTIR = {".webm", ".mkv"}

# Parámetros del protocolo de captura (RF1). Ajustar aquí si el equipo cambia el protocolo.
PROTOCOLO = {
    "fps_objetivo": 30.0,
    "fps_tolerancia": 2.0,       # celulares graban 29.97, 30.0, a veces 29.x variable
    "resolucion_min": (1280, 720),
    "duracion_min_s": 2.0,
}


def cargar_video(filepath: str) -> dict:
    """Abre el video, valida formato y devuelve sus metadatos."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext not in FORMATOS_VALIDOS:
        raise ValueError(f"Formato no soportado: {ext}. Use {sorted(FORMATOS_VALIDOS)}")
    if not os.path.exists(filepath):
        raise ValueError(f"No existe el archivo: {filepath}")

    cap = cv2.VideoCapture(filepath)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)      # videos verticales de celular
    if not cap.isOpened():
        raise ValueError("OpenCV no pudo abrir el video (códec no soportado o archivo dañado).")

    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, f0 = cap.read()
    h, w = (f0.shape[:2] if ok else (0, 0))
    cap.release()
    if not ok:
        raise ValueError("El video no tiene cuadros legibles.")

    return {
        "ruta": filepath,
        "fps": fps,
        "ancho": w,
        "alto": h,
        "n_cuadros": n,
        "duracion_s": n / fps if fps > 0 else 0.0,
        "orientacion": "vertical" if h > w else "horizontal",
    }


def verificar_protocolo_captura(info: dict, protocolo: dict = PROTOCOLO) -> dict:
    """Chequeos automáticos del protocolo. Las condiciones que no se pueden medir
    desde los metadatos (plano sagital, distancia, iluminación) se validan en el
    checklist manual de la GUI o, después, con M2/M3 (p. ej. cuerpo completo visible)."""
    wmin, hmin = protocolo["resolucion_min"]
    lado_largo, lado_corto = max(info["ancho"], info["alto"]), min(info["ancho"], info["alto"])
    chequeos = {
        "fps_ok": abs(info["fps"] - protocolo["fps_objetivo"]) <= protocolo["fps_tolerancia"],
        "resolucion_ok": lado_largo >= wmin and lado_corto >= hmin,
        "duracion_ok": info["duracion_s"] >= protocolo["duracion_min_s"],
    }
    chequeos["protocolo_ok"] = all(chequeos.values())
    return chequeos


def extraer_cuadros_rgb(filepath: str, paso: int = 1, max_cuadros: int | None = None,
                        ancho_max: int | None = None):
    """Genera (indice, cuadro_rgb). `paso` permite saltar cuadros; `ancho_max`
    reescala para acelerar el procesamiento (el 1080p no es necesario para PDI)."""
    cap = cv2.VideoCapture(filepath)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    i = entregados = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % paso == 0:
                if ancho_max and frame.shape[1] > ancho_max:
                    escala = ancho_max / frame.shape[1]
                    frame = cv2.resize(frame, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
                yield i, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                entregados += 1
                if max_cuadros and entregados >= max_cuadros:
                    break
            i += 1
    finally:
        cap.release()


def leer_cuadro(filepath: str, indice: int = 0) -> np.ndarray:
    """Lee un único cuadro RGB (útil en los notebooks de calibración)."""
    cap = cv2.VideoCapture(filepath)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    cap.set(cv2.CAP_PROP_POS_FRAMES, indice)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"No se pudo leer el cuadro {indice}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def estimar_movimiento_camara(filepath: str, paso: int = 3, ancho: int = 360) -> dict:
    """Chequeo de protocolo 'cámara fija en trípode': estima el desplazamiento global entre
    cuadros con correlación de fase (FFT) sobre la imagen en gris reducida.
    Devuelve el desplazamiento medio y máximo en % del ancho de la imagen."""
    cap = cv2.VideoCapture(filepath)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    prev, desp = None, []
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % paso == 0:
            g = cv2.cvtColor(cv2.resize(f, (ancho, int(f.shape[0] * ancho / f.shape[1]))), cv2.COLOR_BGR2GRAY)
            g = np.float32(g)
            if prev is not None:
                (dx, dy), _ = cv2.phaseCorrelate(prev, g, cv2.createHanningWindow(g.shape[::-1], cv2.CV_32F))
                desp.append(np.hypot(dx, dy) / ancho * 100)
            prev = g
        i += 1
    cap.release()
    desp = np.array(desp)
    return {"desp_medio_pct": float(desp.mean()), "desp_p95_pct": float(np.percentile(desp, 95)),
            "camara_fija": bool(np.percentile(desp, 95) < 0.5)}


def medir_calidad_imagen(frame_rgb: np.ndarray) -> dict:
    """Nitidez (varianza del Laplaciano) y exposición (brillo medio, % píxeles saturados)."""
    g = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY)
    return {"nitidez": float(cv2.Laplacian(g, cv2.CV_64F).var()),
            "brillo_medio": float(g.mean()),
            "saturados_pct": float(np.mean((g > 250) | (g < 5)) * 100)}


# ---------------------------------------------------------------------------
# [Iteración 1] Interfaz común de entrada para el pipeline (videos de prueba, cargados o grabados)
# ---------------------------------------------------------------------------
def huella_archivo(filepath: str, bloque: int = 1 << 20) -> str:
    """SHA-256 del archivo: identifica el video de origen sin guardar su nombre (que puede
    contener datos personales) en los registros."""
    import hashlib
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for b in iter(lambda: f.read(bloque), b""):
            h.update(b)
    return h.hexdigest()


def iterar_cuadros(filepath: str, paso: int = 1, lado_mayor_max: int | None = None):
    """Genera (indice, t_ms, cuadro_rgb) con la orientación del celular ya corregida.
    t_ms es la marca de tiempo real del contenedor (sirve para videos de fps variable)."""
    cap = cv2.VideoCapture(filepath)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    try:
        while True:
            if i % paso:
                if not cap.grab():          # descarta sin convertir el cuadro
                    break
                i += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            t_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if not t_ms and i > 0:
                t_ms = i * 1000.0 / fps
            if lado_mayor_max and max(frame.shape[:2]) > lado_mayor_max:
                s = lado_mayor_max / max(frame.shape[:2])
                frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            yield i, float(t_ms), cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            i += 1
    finally:
        cap.release()


def _ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def preparar_contenedor(filepath: str, log=print, forzar: bool = False) -> str:
    """[Iteración 5] Devuelve una ruta que OpenCV puede leer con metadatos completos.
    MP4/MOV/AVI se usan tal cual. WebM/MKV (grabaciones del navegador) se convierten a MP4 H.264 junto al
    original (<nombre>_h264.mp4) con fps variable (-fps_mode vfr): cada cuadro conserva su marca de tiempo,
    que es la que usa el pipeline para fechar las mediciones. No se agrega ni se quita ningún cuadro.
    forzar=True: convierte también un MP4 (algunos navegadores graban MP4 fragmentado sin número de cuadros)."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext not in FORMATOS_A_CONVERTIR and not forzar:
        return filepath
    if not os.path.exists(filepath):
        raise ValueError(f"No existe el archivo: {filepath}")
    exe = _ffmpeg()
    if not exe:
        raise ValueError("Para leer grabaciones del navegador (WebM) se necesita ffmpeg: "
                         "ejecute instalar_kinepose.bat (instala imageio-ffmpeg).")
    destino = os.path.splitext(filepath)[0] + "_h264.mp4"
    if os.path.exists(destino) and os.path.getmtime(destino) >= os.path.getmtime(filepath):
        return destino
    base = [exe, "-y", "-loglevel", "error", "-i", filepath, "-map", "0:v:0", "-an", "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p"]
    ultimo = None
    for sync in (["-fps_mode", "vfr"], ["-vsync", "vfr"]):          # -fps_mode desde ffmpeg 5.1
        r = subprocess.run(base + sync + [destino], capture_output=True, text=True)
        if r.returncode == 0 and os.path.exists(destino) and os.path.getsize(destino) > 0:
            log(f"[M1] grabación {ext} convertida a MP4/H.264 (fps variable, marcas de tiempo originales)")
            return destino
        ultimo = (r.stderr or "").strip().splitlines()[-1:] or ["sin detalle"]
    raise ValueError(f"No se pudo convertir la grabación {ext}: {ultimo[0]}")


def validar_video(filepath: str) -> dict:
    """R_VideoCargado / R_VideoInvalido. Nunca lanza excepción: devuelve
    {"valido": bool, "codigo": str, "mensaje": str, "info": dict | None}."""
    try:
        info = cargar_video(filepath)
    except ValueError as e:
        msg = str(e)
        codigo = ("FORMATO_NO_SOPORTADO" if "Formato" in msg else "NO_EXISTE" if "No existe" in msg
                  else "ILEGIBLE")
        return {"valido": False, "codigo": codigo, "mensaje": msg, "info": None}
    if info["fps"] <= 0 or info["n_cuadros"] <= 0:
        return {"valido": False, "codigo": "SIN_METADATOS", "info": info,
                "mensaje": "El video no informa fps o número de cuadros; no se puede fechar cada medición."}
    return {"valido": True, "codigo": "OK", "mensaje": "Video legible", "info": info}


def evaluar_protocolo(info: dict, evidencia: dict, protocolo: dict = PROTOCOLO) -> list[dict]:
    """Estado de cada condición del protocolo de captura, indicando CÓMO se evaluó.
    estado: "cumple" | "no_cumple" | "estimado" | "no_verificable".
    `evidencia` la entrega el pipeline (análisis de imagen y de landmarks)."""
    c = verificar_protocolo_captura(info, protocolo)
    filas = [
        {"condicion": "Frecuencia de cuadros 30 fps", "fuente": "metadatos",
         "estado": "cumple" if c["fps_ok"] else "no_cumple",
         "detalle": f"{info['fps']:.2f} fps" + ("" if c["fps_ok"] else
                    f"; se analiza a {evidencia.get('fps_analisis', 0):.1f} fps")},
        {"condicion": "Resolución mínima HD", "fuente": "metadatos",
         "estado": "cumple" if c["resolucion_ok"] else "no_cumple",
         "detalle": f"{info['ancho']}x{info['alto']} px"},
        {"condicion": "Duración suficiente", "fuente": "metadatos",
         "estado": "cumple" if c["duracion_ok"] else "no_cumple", "detalle": f"{info['duracion_s']:.1f} s"},
    ]
    if "camara_desp_p95_pct" in evidencia:
        fija = evidencia["camara_desp_p95_pct"] < protocolo.get("camara_fija_p95_pct", 0.5)
        filas.append({"condicion": "Cámara fija", "fuente": "imagen (correlación de fase)",
                      "estado": "estimado" if fija else "no_cumple",
                      "detalle": f"desplazamiento global p95 = {evidencia['camara_desp_p95_pct']:.2f} % del ancho"})
    if "cuerpo_completo_pct" in evidencia:
        ok = evidencia["cuerpo_completo_pct"] >= 80
        filas.append({"condicion": "Cuerpo completo dentro del encuadre", "fuente": "landmarks",
                      "estado": "estimado" if ok else "no_cumple",
                      "detalle": f"{evidencia['cuerpo_completo_pct']:.0f} % de los cuadros con cabeza, "
                                 f"hombros, caderas y tobillos visibles dentro de la imagen"})
    if "vista_estimada" in evidencia:
        esperada = evidencia.get("vista_esperada")
        coincide = esperada is None or evidencia["vista_estimada"] == esperada
        filas.append({"condicion": f"Vista {esperada or ''}".strip(), "fuente": "landmarks (ancho hombros/tronco)",
                      "estado": "estimado" if coincide else "no_cumple",
                      "detalle": f"vista estimada: {evidencia['vista_estimada']} "
                                 f"(razón {evidencia.get('razon_hombros_tronco', float('nan')):.2f})"})
    if np.isfinite(evidencia.get("tamano_sujeto_mediana", float("nan"))):
        ok = evidencia["tamano_sujeto_mediana"] >= evidencia.get("tamano_sujeto_min", 0.35)
        filas.append({"condicion": "Sujeto con tamaño suficiente en el encuadre", "fuente": "landmarks",
                      "estado": "estimado" if ok else "no_cumple",
                      "detalle": f"ocupa {evidencia['tamano_sujeto_mediana'] * 100:.0f} % del lado mayor del cuadro"
                                 + ("" if ok else " (acercar la cámara o recortar el encuadre al grabar)")})
    if "brillo_mediana" in evidencia:
        ok = 40 <= evidencia["brillo_mediana"] <= 220 and evidencia.get("saturados_pct", 0) < 10
        filas.append({"condicion": "Iluminación adecuada", "fuente": "imagen (histograma)",
                      "estado": "estimado" if ok else "no_cumple",
                      "detalle": f"brillo mediano {evidencia['brillo_mediana']:.0f}/255, "
                                 f"{evidencia.get('saturados_pct', 0):.1f} % píxeles saturados"})
    filas += [
        {"condicion": "Distancia cámara-paciente 2,5 m", "fuente": "-", "estado": "no_verificable",
         "detalle": "No se puede medir desde un video 2D sin referencia de escala; requiere confirmación."},
        {"condicion": "Lente estándar (sin gran angular)", "fuente": "-", "estado": "no_verificable",
         "detalle": "Los metadatos no indican el lente usado; requiere confirmación."},
    ]
    return filas
