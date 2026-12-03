"""
Pruebas de la Iteración 6 (versión final): estabilización, catálogo editable, detección automática del ejercicio,
corrección izquierda/derecha de piernas y API del servidor. No usan la cámara ni datos de pacientes reales:
los videos y landmarks son sintéticos y la API se prueba sobre una carpeta temporal que se borra al final.
Ejecutar desde la raíz del proyecto:   python -m pytest tests -q     (o)   python tests/test_iteracion6.py
"""
import json
import os
import shutil
import sys
import tempfile
import threading
import urllib.error
import urllib.request

import numpy as np

RAIZ_PROY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(RAIZ_PROY, "src"))
from kinepose import catalogo  # noqa: E402
from kinepose import config_kinepose as CFG  # noqa: E402
from kinepose import deteccion_ejercicio as detej  # noqa: E402
from kinepose import estabilizacion as stab  # noqa: E402
from kinepose import m4_tracking as m4  # noqa: E402


# ---------------------------------------------------------------------------
# Estabilización
# ---------------------------------------------------------------------------
def _video_tembloroso(ruta, n=50, w=320, h=240, seed=0):
    """Fondo con textura fija + 'cámara' que se traslada al azar (±6 px) en cada cuadro."""
    import cv2
    rng = np.random.default_rng(seed)
    fondo = cv2.GaussianBlur((rng.random((h + 40, w + 40)) * 255).astype(np.uint8), (0, 0), 2)
    fondo = cv2.cvtColor(fondo, cv2.COLOR_GRAY2BGR)
    vw = cv2.VideoWriter(ruta, cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
    desp = rng.integers(-6, 7, size=(n, 2))
    for dx, dy in desp:
        vw.write(np.ascontiguousarray(fondo[20 + dy:20 + dy + h, 20 + dx:20 + dx + w]))
    vw.release()
    return desp


def _movimiento_residual(cuadros):
    import cv2
    g = [np.float32(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY)) for f in cuadros]
    return float(np.median([np.hypot(*cv2.phaseCorrelate(a, b)[0]) for a, b in zip(g, g[1:])]))


def test_decidir_estabilizacion():
    assert stab.decidir("siempre", 0.0, 0.5) is True
    assert stab.decidir("no", 9.0, 0.5) is False
    assert stab.decidir("auto", 0.2, 0.5) is False
    assert stab.decidir("auto", 0.8, 0.5) is True
    assert stab.decidir("auto", float("nan"), 0.5) is False


def test_estabilizacion_reduce_temblor():
    """El movimiento entre cuadros consecutivos baja claramente tras aplicar las matrices de corrección."""
    import cv2
    d = tempfile.mkdtemp()
    try:
        ruta = os.path.join(d, "temblor.mp4")
        _video_tembloroso(ruta)
        r = stab.calcular(ruta, paso=1, lado_mayor=1280, radio_s=1.2, recorte=0.0)
        assert r["aplicada"] and len(r["matrices"]) >= 45
        cap = cv2.VideoCapture(ruta)
        orig, corr, i = [], [], 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            orig.append(rgb)
            corr.append(stab.aplicar(rgb, r["matrices"].get(i)))
            i += 1
        cap.release()
        antes, despues = _movimiento_residual(orig), _movimiento_residual(corr)
        assert antes > 3.0, antes
        assert despues < 0.5 * antes, (antes, despues)
        assert stab.medir_movimiento(ruta, paso=1) > 0.5          # p95 en % del ancho: la cámara se movió
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------------------
# Catálogo editable
# ---------------------------------------------------------------------------
def test_catalogo_base_genericos_y_personalizados():
    d = tempfile.mkdtemp()
    try:
        cat = catalogo.todos(d)
        assert set(CFG.EJERCICIOS) <= set(cat) and set(CFG.EJERCICIOS_GENERICOS) <= set(cat)
        assert cat["sentadilla"]["estado"] == "validado"
        assert cat["aro_frontal"]["estado"] == "pendiente"                      # nombre provisional
        clave = catalogo.crear(d, "Flexión de codo con mancuerna", "codo", "lateral", "de_pie", "lado_visible")
        e = catalogo.obtener(d, clave)
        assert e["origen"] == "personalizado" and e["principal"] == "codo" and "codo" in e["angulos"]
        catalogo.validar(d, "aro_frontal", "Ejercicio con aro (validado)")
        cat = catalogo.todos(d)
        assert cat["aro_frontal"]["estado"] == "validado" and cat["aro_frontal"]["nombre"].endswith("(validado)")
        with open(os.path.join(d, "ejercicios.json"), encoding="utf-8") as f:
            assert clave in json.load(f)["personalizados"]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_mapeo_deteccion_a_catalogo():
    d = tempfile.mkdtemp()
    try:
        el = lambda *a: catalogo.elegir_para_deteccion(d, *a)            # noqa: E731
        assert el("rodilla", "de_pie", "lateral", "sentadilla") == "sentadilla"
        assert el("rodilla", "de_pie", "lateral") == "flexion_rodilla"          # sin patrón: genérico
        assert el("rodilla", "decubito", "lateral") == "elevacion_pierna_colchoneta"
        assert el("codo", "de_pie", "frontal") == "aro_frontal"
        assert el("codo", "de_pie", "lateral") == "flexion_codo"
        assert el("hombro", "de_pie", "lateral") == "balon_lateral"
        assert el("tronco", "de_pie", "lateral") == "inclinacion_tronco"
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---------------------------------------------------------------------------
# Detección automática (landmarks sintéticos de una persona de pie, de lado)
# ---------------------------------------------------------------------------
def _persona_de_pie(n=60, ancho_hombros=8.0):
    lm = np.full((n, 33, 4), np.nan, np.float32)
    for i, (x, y) in {11: (300, 200), 12: (300 + ancho_hombros, 200), 23: (300, 400), 24: (300 + ancho_hombros, 400)}.items():
        lm[:, i] = (x, y, 0, 1.0)
    return lm, np.ones((n, 33), bool)


def test_deteccion_sentadilla_y_codo():
    lm, valid = _persona_de_pie()
    t = np.linspace(0, 2 * np.pi, 60)
    plano = {j: np.full(60, 5.0) for j in detej.TODAS}
    sent = dict(plano, rodilla=5 + 45 * (1 - np.cos(t)), cadera=5 + 35 * (1 - np.cos(t)))
    r = detej.detectar({"emas": sent, "valid": valid}, lm)
    assert r["postura"] == "de_pie" and r["plano"] == "lateral"
    assert r["principal"] == "rodilla" and r["patron"] == "sentadilla" and r["confianza_pct"] >= 80
    codo = dict(plano, codo=10 + 50 * (1 - np.cos(t)))
    r = detej.detectar({"emas": codo, "valid": valid}, lm)
    assert r["principal"] == "codo" and r["patron"] is None
    r = detej.detectar({"emas": plano, "valid": valid}, lm)                    # casi sin movimiento
    assert r["confianza_pct"] <= 40


def test_deteccion_postura_acostada():
    lm, valid = _persona_de_pie()
    lm[:, 23, :2] = (500, 210)
    lm[:, 24, :2] = (500, 218)                                                # tronco horizontal
    postura, _, _ = detej._postura_y_plano(lm, valid)
    assert postura == "decubito"


# ---------------------------------------------------------------------------
# Corrección izquierda/derecha de piernas (portado de dev-hito-3)
# ---------------------------------------------------------------------------
def test_corrige_intercambio_de_piernas():
    n = 40
    lm = np.full((n, 33, 4), np.nan, np.float32)
    izq = {23: (300, 300), 25: (300, 400), 27: (300, 500), 29: (290, 520), 31: (330, 520)}
    der = {24: (420, 300), 26: (440, 400), 28: (460, 500), 30: (450, 520), 32: (490, 520)}
    for i, p in {**izq, **der}.items():
        lm[:, i] = (*p, 0, 1.0)
    original = lm.copy()
    for k in range(18, 22):                                                  # 4 cuadros con piernas cruzadas
        for a, b in ((23, 24), (25, 26), (27, 28), (29, 30), (31, 32)):
            lm[k, [a, b]] = lm[k, [b, a]]
    out, stats = m4.corregir_intercambio_piernas(lm, fps=30.0)
    assert stats["swaps_pierna"] + stats["swaps_pie"] >= 1, stats
    assert np.nanmax(np.abs(out[:, 25:29, :2] - original[:, 25:29, :2])) < 1.0
    out2, stats2 = m4.corregir_intercambio_piernas(original, fps=30.0)       # sin errores: no toca nada
    assert sum(stats2.values()) == 0 and np.allclose(np.nan_to_num(out2), np.nan_to_num(original))


# ---------------------------------------------------------------------------
# API del servidor (carpeta temporal, sin procesar videos)
# ---------------------------------------------------------------------------
def test_api_pacientes_catalogo_y_portal():
    from http.server import ThreadingHTTPServer
    from kinepose import servidor_kinepose as srv
    nombre_tmp = "_prueba_api_" + os.urandom(3).hex()
    previo = srv.RAIZ
    srv.RAIZ = nombre_tmp
    http = ThreadingHTTPServer(("127.0.0.1", 0), srv.Manejador)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{http.server_address[1]}"

    def llamar(ruta, cuerpo=None):
        req = urllib.request.Request(base + ruta, data=None if cuerpo is None else json.dumps(cuerpo).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read() or b"{}")
    try:
        assert llamar("/api/estado")[0] == 200
        st, r = llamar("/api/pacientes", {"nombre": "Ana María", "diagnostico": "prueba"})
        assert st == 200 and r["id"] == "P001"                                # ID automático
        st, _ = llamar("/api/pacientes", {"nombre": "<script>"})
        assert st == 400                                                      # nombre inválido
        st, _ = llamar("/api/pacientes", {})                                  # el nombre es opcional
        assert st == 200
        llamar("/api/pacientes/P001", {"nombre": "Ana", "diagnostico": "rodilla"})
        lista = llamar("/api/pacientes")[1]
        assert [p.get("nombre") for p in lista][:1] == ["Ana"] and len(lista) == 2
        st, r = llamar("/api/ejercicios", {"nombre": "Puente de glúteo", "principal": "cadera",
                                           "vista": "lateral", "posicion": "decubito", "lateralidad": "lado_visible"})
        assert st == 200
        assert any(e["clave"] == r["clave"] for e in llamar("/api/ejercicios")[1])
        llamar("/api/portal/P001", {"asignar": r["clave"], "series": "3", "repeticiones": "12", "indicaciones": "lento"})
        vista = llamar("/api/portal/P001")[1]
        a = vista["asignados"][0]
        assert vista["nombre"] == "Ana" and a["series"] == 3 and a["repeticiones"] == 12 and a["indicaciones"] == "lento"
        assert llamar("/api/sesion/P001/no_existe/eliminar", {})[0] in (400, 404)
        # ningún nombre de paciente queda en nombres de carpetas
        for _, dirs, _ in os.walk(nombre_tmp):
            assert not any("Ana" in x for x in dirs)
    finally:
        http.shutdown()
        srv.RAIZ = previo
        shutil.rmtree(os.path.join(srv.BASE, nombre_tmp), ignore_errors=True)


if __name__ == "__main__":
    for nombre, fn in list(globals().items()):
        if nombre.startswith("test_"):
            fn()
            print("OK", nombre)
