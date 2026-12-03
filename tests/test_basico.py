"""
Pruebas mínimas y verificables (Iteraciones 1-5). Las de la Iteración 5 generan videos sintéticos con ffmpeg/OpenCV;
si falta ffmpeg o no hay sesiones guardadas, esas pruebas se informan como OMITIDAS (no como aprobadas).
Ejecutar desde la raíz del proyecto:   python -m pytest tests -q     (o)   python tests/test_basico.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kinepose import config_kinepose as CFG  # noqa: E402
from kinepose import m3_pose as m3  # noqa: E402
from kinepose import m4_tracking as m4  # noqa: E402


def _lm_con(puntos: dict) -> np.ndarray:
    """Un cuadro (1,33,4) con los puntos indicados (índice -> (x, y)) y visibilidad 1."""
    lm = np.full((1, 33, 4), np.nan, np.float32)
    for i, (x, y) in puntos.items():
        lm[0, i] = (x, y, 0, 1.0)
    return lm


def test_angulo_3p_conocidos():
    a, b = np.array([[0.0, 0.0]]), np.array([[1.0, 0.0]])
    # tolerancia 0.01°: angulo_3p suma 1e-9 al denominador para evitar división por cero
    assert np.isclose(m3.angulo_3p(a, b, np.array([[2.0, 0.0]]))[0], 180.0, atol=0.01)   # recto
    assert np.isclose(m3.angulo_3p(a, b, np.array([[1.0, 1.0]]))[0], 90.0)    # ángulo recto


def test_flexion_rodilla_90():
    # cadera arriba de la rodilla, tobillo hacia adelante: rodilla a 90° (flexión clínica 90°)
    lm = _lm_con({m3.L.RIGHT_HIP: (100, 100), m3.L.RIGHT_KNEE: (100, 200), m3.L.RIGHT_ANKLE: (200, 200)})
    v = m3.angulo_clinico(lm, CFG.DEF_ANGULOS["rodilla"], "der")
    assert np.isclose(v[0], 90.0)


def test_extension_completa_es_cero():
    lm = _lm_con({m3.L.RIGHT_HIP: (100, 100), m3.L.RIGHT_KNEE: (100, 200), m3.L.RIGHT_ANKLE: (100, 300)})
    assert np.isclose(m3.angulo_clinico(lm, CFG.DEF_ANGULOS["rodilla"], "der")[0], 0.0, atol=0.01)


def test_elevacion_brazo_y_tronco():
    lm = _lm_con({m3.L.LEFT_HIP: (100, 300), m3.L.LEFT_SHOULDER: (100, 100), m3.L.LEFT_ELBOW: (200, 100)})
    assert np.isclose(m3.angulo_clinico(lm, CFG.DEF_ANGULOS["hombro"], "izq")[0], 90.0)   # brazo horizontal
    assert np.isclose(m3.angulo_clinico(lm, CFG.DEF_ANGULOS["tronco"], "izq")[0], 0.0)    # tronco vertical


def test_baja_visibilidad_da_nan():
    lm = _lm_con({m3.L.RIGHT_HIP: (100, 100), m3.L.RIGHT_KNEE: (100, 200), m3.L.RIGHT_ANKLE: (200, 200)})
    lm[0, m3.L.RIGHT_ANKLE, 3] = 0.2
    assert np.isnan(m3.angulo_clinico(lm, CFG.DEF_ANGULOS["rodilla"], "der")[0])


def test_ema_no_rellena_huecos_y_se_reinicia():
    t = np.arange(10) / 30.0
    x = np.array([0, 0, 0, np.nan, np.nan, 10, 10, 10, 10, 10], float)
    y = m4.suavizar_trayectorias_ema(x, t, tau_s=0.1, hueco_max_s=0.5)
    assert np.isnan(y[3]) and np.isnan(y[4])          # no inventa valores
    assert 0 < y[5] < 10                               # hueco corto: sigue filtrando
    y2 = m4.suavizar_trayectorias_ema(x, t, tau_s=0.1, hueco_max_s=0.05)
    assert y2[5] == 10                                 # hueco largo: reinicia


def test_salto_del_cuerpo():
    T = 5
    lm = np.zeros((T, 33, 4), np.float32)
    lm[..., 3] = 1
    for i in range(T):
        lm[i, [11, 12], :2] = [[100, 100], [120, 100]]
        lm[i, [23, 24], :2] = [[100, 200], [120, 200]]
    lm[3, :, 0] += 400                                 # salto de 4 troncos en 1/30 s
    valid = m4.validar_confianza_articular(lm)
    c = m4.verificar_continuidad_temporal(lm, valid, np.arange(T) / 30.0, max_torsos_por_s=7.5)
    assert c["salto"][3] and not c["salto"][1]


def test_backend_disponible():
    """Documenta qué backend de MediaPipe se usará en este equipo (no falla si no hay MediaPipe)."""
    try:
        e = m3.EstimadorPose(ruta_modelo_tasks=os.path.join(os.path.dirname(__file__), "..",
                                                            CFG.PARAMETROS["ruta_modelo_tasks"]))
        print("MediaPipe:", e.descripcion())
        e.close()
    except ImportError:
        print("MediaPipe no instalado")
    except RuntimeError as err:
        print("MediaPipe sin backend utilizable:", err)


def test_segmentar_repeticiones_con_pausas():
    """3 repeticiones de 2 s (0->60->0°) separadas por pausas de 4 s: la repetición no debe incluir
    la pausa y el rango debe medirse desde el reposo (60°)."""
    fps = 30
    rep = 30 * (1 - np.cos(np.linspace(0, 2 * np.pi, 2 * fps)))        # 0 -> 60 -> 0 en 2 s
    pausa = np.zeros(4 * fps)
    serie = np.concatenate([pausa, rep, pausa, rep, pausa, rep, pausa])
    reps = m3.segmentar_repeticiones(serie, fps)
    assert len(reps) == 3
    for r in reps:
        assert 1.2 <= r["duracion_s"] <= 2.1                            # sin la pausa
        assert abs(r["rom"] - 60) < 1 and r["completa"] and not r["atipica"]


def test_segmentar_sin_movimiento():
    assert m3.segmentar_repeticiones(np.full(300, 40.0) + np.random.default_rng(0).normal(0, 1, 300), 30) == []


def _sesion_falsa(**kw):
    s = {"paciente": "P1", "sesion_id": "a", "fecha": "2026-01-01", "ejercicio": "sentadilla", "sha": "x",
         "principal": "rodilla", "lados": ["der"], "ej": CFG.EJERCICIOS["sentadilla"], "validos_pct": {"rodilla": 100},
         "protocolo": [], "version": "v", "mediapipe": {}, "plataforma": "p", "etiqueta": "e"}
    s.update(kw)
    return s


def test_comparabilidad_bloqueos():
    from kinepose import m5_comparador as m5
    ref = _sesion_falsa()
    niveles = lambda av: [a["nivel"] for a in av]
    assert "bloqueo" in niveles(m5.verificar_comparabilidad(ref, _sesion_falsa(sesion_id="b", ejercicio="aro_frontal")))
    assert "bloqueo" in niveles(m5.verificar_comparabilidad(ref, _sesion_falsa(sesion_id="b")))          # mismo video
    assert "bloqueo" in niveles(m5.verificar_comparabilidad(ref, _sesion_falsa()))                       # misma sesión
    ok = m5.verificar_comparabilidad(ref, _sesion_falsa(sesion_id="b", sha="y", fecha="2026-02-01"))
    assert "bloqueo" not in niveles(ok)


# ---------------------------------------------------------------------------
# Iteración 5
# ---------------------------------------------------------------------------
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402


try:                                   # con pytest se informa como "skipped"; sin pytest, como OMITIDA
    import pytest
    Omitida = pytest.skip.Exception
except ImportError:
    class Omitida(Exception):
        pass


def test_webm_de_camara_se_convierte_conservando_tiempos():
    """Una grabación WebM (como la del navegador) se convierte a MP4 sin perder ni inventar cuadros."""
    from kinepose import m1_adquisicion as m1
    exe = m1._ffmpeg()
    if not exe:
        raise Omitida("sin ffmpeg")
    d = tempfile.mkdtemp()
    try:
        webm = os.path.join(d, "grabacion_camara.webm")
        r = subprocess.run([exe, "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=30",
                            "-t", "3", "-c:v", "libvpx", "-b:v", "500k", webm], capture_output=True)
        if r.returncode:
            raise Omitida("este ffmpeg no codifica VP8")
        mp4 = m1.preparar_contenedor(webm, log=lambda *_: None)
        assert mp4.endswith("_h264.mp4") and os.path.exists(mp4)
        v = m1.validar_video(mp4)
        assert v["valido"], v
        assert abs(v["info"]["n_cuadros"] - 90) <= 1 and abs(v["info"]["duracion_s"] - 3.0) < 0.1
        assert m1.preparar_contenedor(os.path.join(d, "x.mp4")) == os.path.join(d, "x.mp4")   # MP4: sin cambios
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_vista_segmentacion_sintetica():
    """M2 automático sobre un 'sujeto' oscuro en fondo claro: la máscara contiene las articulaciones."""
    import cv2
    from kinepose import pipeline_kinepose as pk
    d = tempfile.mkdtemp()
    try:
        ruta = os.path.join(d, "s.mp4")
        vw = cv2.VideoWriter(ruta, cv2.VideoWriter_fourcc(*"mp4v"), 30, (320, 240))
        for _ in range(30):
            fr = np.full((240, 320, 3), 225, np.uint8)
            cv2.rectangle(fr, (140, 40), (180, 220), (30, 30, 30), -1)
            vw.write(fr)
        vw.release()
        lm = np.full((30, 33, 4), np.nan, np.float32)
        for i in pk.ARTIC_SEG:
            lm[:, i] = (160, 50 + i * 5, 0, 1.0)
        out = pk.vista_segmentacion(ruta, os.path.join(d, "seg.png"), np.arange(30), np.arange(30) / 30, lm,
                                    np.ones(30, bool), None, 1280)
        assert os.path.exists(os.path.join(d, "seg.png"))
        assert out["articulaciones_en_mascara_pct_mediana"] == 100
        assert abs(out["area_sujeto_pct_mediana"] - 100 * 41 * 181 / (320 * 240)) < 2.0
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_informe_pdf_de_comparacion():
    """Exporta el informe PDF de una comparación real, en una copia temporal de los resultados."""
    import json
    from kinepose import m5_comparador as m5
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "resultados")
    par = None
    for pid in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        ses = m5.listar_sesiones(base, pid) if os.path.exists(os.path.join(base, pid, "sesiones.json")) else []
        for a in ses:
            b = next((x for x in ses if x["ejercicio"] == a["ejercicio"] and x["video_sha256"] != a["video_sha256"]), None)
            if b:
                par = (pid, a, b)
                break
        if par:
            break
    if not par:
        raise Omitida("no hay dos sesiones comparables guardadas")
    pid, a, b = par
    d = tempfile.mkdtemp()
    try:
        for s in (a, b):
            dst = os.path.join(d, pid, s["carpeta"])
            os.makedirs(dst)
            for f in ("series.npz", "calidad.json", "registro.json"):
                shutil.copy(os.path.join(base, pid, s["carpeta"], f), dst)
        with open(os.path.join(d, pid, "sesiones.json"), "w", encoding="utf-8") as f:
            json.dump([a, b], f)
        ruta = m5.exportar_informe_pdf(d, pid, a["sesion_id"], b["sesion_id"])
        with open(ruta, "rb") as f:
            assert f.read(5) == b"%PDF-"
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    for nombre, fn in list(globals().items()):
        if nombre.startswith("test_"):
            try:
                fn()
                print("OK", nombre)
            except Omitida as e:
                print("OMITIDA", nombre, f"({e})")
