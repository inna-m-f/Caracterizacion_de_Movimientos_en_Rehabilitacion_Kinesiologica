"""
KinePose · servidor local (Iteraciones 4-5): conecta la interfaz index.html con el motor Python.

    python servidor_kinepose.py            -> http://127.0.0.1:8766  (abre el navegador)

Decisiones:
  - Solo biblioteca estándar (http.server): no se agregan frameworks. La interfaz existente (index.html)
    se conserva y ahora lee datos reales en vez de los datos simulados.
  - Escucha SOLO en 127.0.0.1: los videos y resultados no salen del computador.
  - Los videos se procesan de a uno (MediaPipe usa mucha CPU) en un hilo de trabajo; la interfaz consulta
    el avance. Los videos subidos se guardan en entradas/<paciente>/ (fuera de git).
  - Dos perfiles separados: kinesiólogo (todo el historial) y paciente (portal: ejercicios asignados,
    envío de videos y SOLO las sesiones que el kinesiólogo decidió compartir).
  - [Iteración 5] Grabación con la cámara del computador desde el navegador (MediaRecorder). La grabación llega
    como WebM (o MP4) por el MISMO endpoint /api/procesar que un archivo cargado y pasa por el mismo pipeline;
    M1 la convierte a MP4 antes de analizarla. La cámara en vivo solo funciona en 127.0.0.1 (contexto seguro):
    el servidor sigue sin abrirse a la red.

API (JSON):
  GET  /api/estado                          versión, MediaPipe, trabajos
  GET  /api/ejercicios                      catálogo de config_kinepose
  GET  /api/pacientes                       pacientes registrados y con sesiones
  POST /api/pacientes                       {id, diagnostico}
  GET  /api/pacientes/<id>                  ficha + sesiones (resumen) + portal
  GET  /api/sesion/<id>/<sesion>            detalle: calidad, series reducidas, URLs de video y gráfico
  POST /api/procesar?paciente&ejercicio&fecha&nombre&origen&conf&captura   (cuerpo = archivo o grabación)
  POST /api/procesar_ejemplo                {paciente}: procesa sentadilla_sesion1.mp4
  GET  /api/trabajos/<id>                   avance del procesamiento
  GET  /api/comparar?paciente&ref&act       comparación M5 + datos del visor animado
  GET  /api/informe?paciente&ref&act        genera informe.pdf de la comparación y devuelve su URL
  POST /api/notas                           {paciente, ref, act, texto}
  POST /api/portal/<id>                     {asignar: clave} | {quitar: clave} | {compartir: sesion, valor: bool}
  GET  /api/portal/<id>                     vista del paciente (solo lo compartido)
  GET  /resultados/...                      archivos de resultados (video con soporte de rangos)
"""
from __future__ import annotations

import datetime as dt
import json
import mimetypes
import os
import queue
import re
import shutil
import sys
import threading
import time
import traceback
import urllib.parse
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BASE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
os.chdir(BASE)
_SRC = os.path.join(BASE, "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from kinepose import config_kinepose as CFG  # noqa: E402
from kinepose import catalogo  # noqa: E402

RAIZ = "resultados"
ENTRADAS = "entradas"
PUERTO = 8766
MAX_BYTES = 2 * 1024 * 1024 * 1024        # videos largos de celular (p. ej. 3,5 min a 1080p60 ≈ 0,7 GB)
ID_OK = re.compile(r"[A-Za-z0-9_-]{1,32}")
LOCK = threading.Lock()
TRABAJOS: dict[str, dict] = {}
COLA: "queue.Queue[str]" = queue.Queue()


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
def _leer_json(ruta, defecto):
    try:
        with open(ruta, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return defecto


def _escribir_json(ruta, obj):
    os.makedirs(os.path.dirname(ruta), exist_ok=True)
    tmp = ruta + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, ruta)


NOMBRE_OK = re.compile(r"[^\W\d_][\w .'-]{0,59}", re.UNICODE)


def registro_pacientes() -> list[dict]:
    """resultados/pacientes.json (ID + nombre opcional escrito por el kinesiólogo + diagnóstico) + carpetas
    con sesiones. El nombre es un DATO local: nunca está en el código, ni en nombres de carpetas, ni en los
    registros de procesamiento (que usan solo el ID)."""
    reg = {p["id"]: p for p in _leer_json(os.path.join(RAIZ, "pacientes.json"), [])}
    if os.path.isdir(RAIZ):
        for d in os.listdir(RAIZ):
            if os.path.exists(os.path.join(RAIZ, d, "sesiones.json")) and d not in reg:
                reg[d] = {"id": d, "diagnostico": "", "creado": None}
    return sorted(reg.values(), key=lambda p: p["id"])


def portal(pid: str) -> dict:
    p = _leer_json(os.path.join(RAIZ, pid, "portal.json"), {})
    p.setdefault("asignados", [])
    p.setdefault("compartidas", [])
    # [It6] cada asignación lleva pauta: series, repeticiones e indicaciones (antes era solo la clave)
    p["asignados"] = [a if isinstance(a, dict) else {"clave": a, "series": None, "repeticiones": None,
                                                    "indicaciones": ""} for a in p["asignados"]]
    return p


def sesiones(pid: str) -> list[dict]:
    out = []
    for s in _leer_json(os.path.join(RAIZ, pid, "sesiones.json"), []):
        cal = _leer_json(os.path.join(RAIZ, pid, s["carpeta"], "calidad.json"), {})
        q = cal.get("angulos", {}).get(s["angulo_principal"], {})
        # rango representativo: mediana del rango de las repeticiones completas y no atípicas; el rango global
        # de la sesión incluye movimientos de acomodo al inicio/fin y exagera las diferencias
        buenas = [r["rom"] for r in cal.get("repeticiones_experimental", []) if r.get("completa") and not r.get("atipica")]
        rom_rep = float(sorted(buenas)[len(buenas) // 2]) if buenas else None
        out.append({**s, "ejercicio_nombre": CAT().get(s["ejercicio"], {}).get("nombre", s["ejercicio"]),
                    "principal_nombre": q.get("nombre", s["angulo_principal"]), "max_deg": q.get("max_deg"),
                    "rom_rep_deg": rom_rep, "rom_ref_deg": rom_rep if rom_rep is not None else s.get("rango_principal_deg"),
                    "advertencias": cal.get("advertencias", []),
                    "rangos_deg": {k: v.get("rango_deg") for k, v in cal.get("angulos", {}).items()},
                    "nombres_angulos": {k: v.get("nombre", k) for k, v in cal.get("angulos", {}).items()},
                    "n_repeticiones": len(cal.get("repeticiones_experimental", []))})
    return out


def CAT() -> dict:
    return catalogo.todos(RAIZ)


def resumen_paciente(p: dict) -> dict:
    ses = sesiones(p["id"])
    evol = None
    por_ej: dict[str, list] = {}
    for s in ses:
        por_ej.setdefault(s["ejercicio"], []).append(s)
    for ej, lista in por_ej.items():         # evolución: primer vs último video DISTINTO del mismo ejercicio
        unicos = list({s["video_sha256"]: s for s in lista}.values())
        if len(unicos) >= 2 and unicos[0]["rom_ref_deg"] is not None and unicos[-1]["rom_ref_deg"] is not None:
            dif = unicos[-1]["rom_ref_deg"] - unicos[0]["rom_ref_deg"]
            evol = {"ejercicio": ej, "dif": dif, "ejercicio_nombre": unicos[-1]["ejercicio_nombre"],
                    "principal": unicos[-1]["principal_nombre"], "misma_fecha": unicos[0]["fecha"] == unicos[-1]["fecha"],
                    # tendencia descriptiva del rango (no es un juicio clínico): ±5° se considera estable
                    "tendencia": "estable" if abs(dif) < 5 else "sube" if dif > 0 else "baja"}
    ultimo = next((s["rom_ref_deg"] for s in reversed(ses) if s.get("rom_ref_deg") is not None), None)
    pend = sum(1 for s in ses if (s.get("deteccion") or {}).get("confirmado") is False)
    return {**p, "n_sesiones": len(ses), "ultima": ses[-1]["fecha"] if ses else None, "evolucion": evol,
            "ultimo_rango": ultimo, "por_confirmar": pend,
            "enviadas_paciente": sum(1 for s in ses if s.get("origen") == "paciente")}


def detalle_sesion(pid: str, sid: str) -> dict:
    import numpy as np
    ent = next((s for s in _leer_json(os.path.join(RAIZ, pid, "sesiones.json"), []) if s["sesion_id"] == sid), None)
    if ent is None:
        raise KeyError("sesión no encontrada")
    carpeta = os.path.join(RAIZ, pid, ent["carpeta"])
    cal = _leer_json(os.path.join(carpeta, "calidad.json"), {})
    reg = _leer_json(os.path.join(carpeta, "registro.json"), {})
    d = np.load(os.path.join(carpeta, "series.npz"))
    t = d["t_s"]
    paso = max(1, len(t) // 600)                         # el gráfico no necesita más de ~600 puntos
    series = {k[5:]: [None if not np.isfinite(v) else round(float(v), 2) for v in d[k][::paso]]
              for k in d.files if k.startswith("ema__")}
    url = lambda f: "/" + "/".join([RAIZ, pid, *ent["carpeta"].replace("\\", "/").split("/"), f]) if os.path.exists(
        os.path.join(carpeta, f)) else None
    return {"sesion": ent, "calidad": cal, "t": [round(float(x), 3) for x in t[::paso]], "series": series,
            "video": url("video_anotado.mp4"), "grafico": url("angulos.png"), "resumen_txt": url("resumen.txt"),
            "segmentacion": url("segmentacion.png"),
            "csv": url("series.csv"), "procesado": {k: reg.get(k) for k in ("procesado_en", "tiempo_procesamiento_s",
                                                                             "version_pipeline", "origen",
                                                                             "captura", "estabilizacion")},
            "ejercicio_nombre": CAT().get(ent["ejercicio"], {}).get("nombre", ent["ejercicio"]),
            "puede_reprocesar": bool(reg.get("ruta_entrada")) and os.path.exists(reg.get("ruta_entrada") or ""),
            "mediapipe": reg.get("mediapipe"), "compartida": sid in portal(pid)["compartidas"]}


# ---------------------------------------------------------------------------
# Trabajos de procesamiento (un hilo, uno a la vez)
# ---------------------------------------------------------------------------
ETAPAS = ["Preparar y validar el video (protocolo)", "Detectar articulaciones (MediaPipe)", "Seguir el movimiento cuadro a cuadro",
          "Generar video anotado y guardar"]


def _trabajador():
    from kinepose.pipeline_kinepose import ErrorKinePose, procesar_sesion
    while True:
        jid = COLA.get()
        t = TRABAJOS[jid]
        t.update(estado="procesando", inicio=time.time())

        def avance(p, t=t):
            t["progreso"] = round(float(p), 3)
            t["etapa"] = 1 if p < 0.5 else 2 if p < 0.95 else 3

        def log(msg, t=t):
            t["log"].append(str(msg))
        try:
            t["etapa"] = 0
            r = procesar_sesion(t["video"], t["paciente"], t["ejercicio"], t["fecha"], RAIZ, progreso=avance,
                                log=log, confirmaciones=t["confirmaciones"], origen=t["origen"],
                                captura=t.get("captura", "archivo"), estabilizar=t.get("estabilizar", "auto"))
            if t.get("reemplaza") and t["reemplaza"] != r["sesion_id"]:     # cambio de ejercicio: la sesión
                retirar_sesion(t["paciente"], t["reemplaza"], papelera=True)   # anterior va a la papelera
            if t.get("reemplaza"):
                marcar_confirmada(t["paciente"], r["sesion_id"])               # la eligió el kinesiólogo
            det = r["calidad"].get("deteccion_ejercicio")
            t.update(estado="listo", progreso=1.0, etapa=4, sesion_id=r["sesion_id"],
                     advertencias=r["calidad"]["advertencias"],
                     deteccion=({k: det[k] for k in ("ejercicio", "ejercicio_nombre", "confianza_pct", "explicacion")}
                                if det else None))
        except ErrorKinePose as e:
            t.update(estado="error", error=f"[{e.codigo}] {e}")
        except Exception as e:                                   # se informa a la interfaz, no se oculta
            t.update(estado="error", error=f"Error inesperado: {e}")
            t["log"].append(traceback.format_exc())
        t["fin"] = time.time()


def retirar_sesion(pid: str, sid: str, papelera: bool = True) -> bool:
    """Quita una sesión del historial. Su carpeta NO se borra: se mueve a resultados/_papelera/ (recuperable)."""
    with LOCK:
        ruta = os.path.join(RAIZ, pid, "sesiones.json")
        lista = _leer_json(ruta, [])
        ent = next((s for s in lista if s["sesion_id"] == sid), None)
        if ent is None:
            return False
        _escribir_json(ruta, [s for s in lista if s["sesion_id"] != sid])
        src = os.path.join(RAIZ, pid, ent["carpeta"])
        if papelera and os.path.isdir(src):
            dst = os.path.join(RAIZ, "_papelera", pid, f"{sid}_{dt.datetime.now():%Y%m%d%H%M%S}")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.move(src, dst)
        p = portal(pid)
        if sid in p["compartidas"]:
            p["compartidas"].remove(sid)
            _escribir_json(os.path.join(RAIZ, pid, "portal.json"), p)
    return True


def marcar_confirmada(pid: str, sid: str) -> None:
    """El kinesiólogo confirma el ejercicio de una sesión detectada automáticamente."""
    with LOCK:
        ruta = os.path.join(RAIZ, pid, "sesiones.json")
        lista = _leer_json(ruta, [])
        for s in lista:
            if s["sesion_id"] == sid and s.get("deteccion"):
                s["deteccion"]["confirmado"] = True
                cal_r = os.path.join(RAIZ, pid, s["carpeta"], "calidad.json")
                cal = _leer_json(cal_r, {})
                if cal.get("deteccion_ejercicio"):
                    cal["deteccion_ejercicio"]["confirmado"] = True
                    _escribir_json(cal_r, cal)
        _escribir_json(ruta, lista)


def encolar(video, paciente, ejercicio, fecha, origen, confirmaciones, captura="archivo", estabilizar="auto",
            reemplaza=None):
    jid = uuid.uuid4().hex[:12]
    TRABAJOS[jid] = {"id": jid, "estado": "en_cola", "progreso": 0.0, "etapa": 0, "etapas": ETAPAS,
                     "video": video, "paciente": paciente, "ejercicio": ejercicio, "fecha": fecha, "origen": origen,
                     "captura": captura, "estabilizar": estabilizar, "reemplaza": reemplaza,
                     "confirmaciones": confirmaciones, "log": [], "creado": time.time()}
    COLA.put(jid)
    return jid


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
class Manejador(BaseHTTPRequestHandler):
    server_version = "KinePose/0.6"

    def log_message(self, fmt, *args):            # registro breve, sin datos de los pacientes
        if "/api/trabajos/" not in self.path:
            sys.stderr.write(f"[{self.log_date_time_string()}] {self.command} {self.path.split('?')[0]}\n")

    # ---- respuestas ----
    def _json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def _error(self, code, msg):
        self._json({"error": msg}, code)

    def _cuerpo_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def _archivo(self, ruta):
        """Archivo estático con soporte de Range (necesario para adelantar/retroceder un video)."""
        tam = os.path.getsize(ruta)
        tipo = mimetypes.guess_type(ruta)[0] or "application/octet-stream"
        if ruta.endswith((".txt", ".csv")):
            tipo += "; charset=utf-8"
        ini, fin, code = 0, tam - 1, 200
        rango = self.headers.get("Range")
        if rango and rango.startswith("bytes="):
            a, _, b = rango[6:].partition("-")
            ini = int(a) if a else max(0, tam - int(b))
            fin = int(b) if a and b else tam - 1
            fin = min(fin, tam - 1)
            code = 206
        self.send_response(code)
        self.send_header("Content-Type", tipo)
        self.send_header("Accept-Ranges", "bytes")
        # [Iteración 6] sin esto el navegador seguía mostrando la interfaz anterior (y gráficos viejos tras
        # reprocesar): «no-cache» obliga a pedir de nuevo el archivo; es un servidor local, el costo es mínimo.
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(fin - ini + 1))
        if code == 206:
            self.send_header("Content-Range", f"bytes {ini}-{fin}/{tam}")
        self.end_headers()
        with open(ruta, "rb") as f:
            f.seek(ini)
            restante = fin - ini + 1
            while restante > 0:
                trozo = f.read(min(1 << 20, restante))
                if not trozo:
                    break
                try:
                    self.wfile.write(trozo)
                except (BrokenPipeError, ConnectionResetError):
                    return
                restante -= len(trozo)

    # ---- GET ----
    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
        partes = [urllib.parse.unquote(p) for p in u.path.strip("/").split("/") if p]
        try:
            if partes == ["favicon.ico"]:
                self.send_response(204); self.end_headers(); return
            if not partes or partes == ["index.html"]:
                return self._archivo(os.path.join(CFG.WEB_DIR, "index.html"))
            if partes[0] == RAIZ:                                   # resultados: solo dentro de la carpeta
                ruta = os.path.realpath(os.path.join(BASE, *partes))
                if not ruta.startswith(os.path.realpath(os.path.join(BASE, RAIZ)) + os.sep) or not os.path.isfile(ruta):
                    return self._error(404, "no encontrado")
                return self._archivo(ruta)
            if partes[0] != "api":
                return self._error(404, "no encontrado")
            r = partes[1:]
            if r == ["estado"]:
                return self._json(self._estado())
            if r == ["ejercicios"]:
                return self._json([{"clave": k, **{c: e.get(c) for c in ("nombre", "vista", "posicion", "angulos",
                                                                         "principal", "lateralidad", "origen",
                                                                         "estado")},
                                    "principal_nombre": CFG.DEF_ANGULOS[e["principal"]]["nombre"]}
                                   for k, e in CAT().items() if not e.get("oculto")])
            if r == ["pacientes"]:
                return self._json([resumen_paciente(p) for p in registro_pacientes()])
            if len(r) == 2 and r[0] == "pacientes":
                p = next((x for x in registro_pacientes() if x["id"] == r[1]), None)
                if p is None:
                    return self._error(404, "paciente no encontrado")
                return self._json({**resumen_paciente(p), "sesiones": sesiones(r[1]), "portal": portal(r[1])})
            if len(r) == 3 and r[0] == "sesion":
                return self._json(detalle_sesion(r[1], r[2]))
            if len(r) == 2 and r[0] == "trabajos":
                t = TRABAJOS.get(r[1])
                if t is None:
                    return self._error(404, "trabajo no encontrado")
                return self._json({k: v for k, v in t.items() if k not in ("video", "confirmaciones")})
            if r == ["comparar"]:
                return self._json(self._comparar(q))
            if r == ["informe"]:
                from kinepose import m5_comparador as m5
                pid, ref, act = q.get("paciente", ""), q.get("ref", ""), q.get("act", "")
                if not ID_OK.fullmatch(pid) or not all(re.fullmatch(r"[A-Za-z0-9_-]{1,80}", x) for x in (ref, act)):
                    return self._error(400, "parámetros inválidos")
                m5.exportar_informe_pdf(RAIZ, pid, ref, act)
                return self._json({"url": "/" + "/".join([RAIZ, pid, "comparaciones", f"{ref}__vs__{act}",
                                                           "informe.pdf"])})
            if len(r) == 2 and r[0] == "portal":
                return self._json(self._vista_portal(r[1]))
            return self._error(404, "ruta desconocida")
        except KeyError as e:
            return self._error(404, str(e))
        except Exception as e:
            traceback.print_exc()
            return self._error(500, f"{type(e).__name__}: {e}")

    # ---- POST ----
    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
        partes = [p for p in u.path.strip("/").split("/") if p]
        try:
            if partes == ["api", "procesar"]:
                return self._recibir_video(q)
            if partes == ["api", "procesar_ejemplo"]:
                b = self._cuerpo_json()
                pid = b.get("paciente", "")
                if not ID_OK.fullmatch(pid):
                    return self._error(400, "ID de paciente inválido")
                ej = b.get("ejercicio") or "sentadilla"
                if ej != "auto" and ej not in CAT():
                    return self._error(400, "Ejercicio desconocido")
                jid = encolar(os.path.join(CFG.DATA_VIDEOS_DIR, "sentadilla_sesion1.mp4"), pid, ej, b.get("fecha") or None,
                              "kinesiologo", b.get("confirmaciones") or {}, estabilizar=b.get("estabilizar") or "auto")
                return self._json({"trabajo": jid})
            if partes == ["api", "ejercicios"]:
                b = self._cuerpo_json()
                try:
                    clave = catalogo.crear(RAIZ, b.get("nombre", ""), b.get("principal", ""), b.get("vista", "lateral"),
                                           b.get("posicion", "de_pie"), b.get("lateralidad", "lado_visible"))
                except ValueError as e:
                    return self._error(400, str(e))
                return self._json({"ok": True, "clave": clave})
            if len(partes) == 4 and partes[:2] == ["api", "ejercicios"] and partes[3] == "validar":
                b = self._cuerpo_json()
                try:
                    e = catalogo.validar(RAIZ, partes[2], b.get("nombre"))
                except ValueError as ex:
                    return self._error(400, str(ex))
                return self._json({"ok": True, "ejercicio": e})
            if len(partes) == 5 and partes[:2] == ["api", "sesion"] and ID_OK.fullmatch(partes[2]):
                pid, sid, acc = partes[2], partes[3], partes[4]
                if acc == "confirmar":
                    marcar_confirmada(pid, sid)
                    return self._json({"ok": True})
                if acc == "eliminar":
                    if not retirar_sesion(pid, sid, papelera=True):
                        return self._error(404, "sesión no encontrada")
                    return self._json({"ok": True})
                if acc == "reprocesar":
                    b = self._cuerpo_json()
                    ej = b.get("ejercicio", "")
                    if ej != "auto" and ej not in CAT():
                        return self._error(400, "Ejercicio desconocido")
                    ent = next((s for s in _leer_json(os.path.join(RAIZ, pid, "sesiones.json"), [])
                                if s["sesion_id"] == sid), None)
                    if ent is None:
                        return self._error(404, "sesión no encontrada")
                    reg = _leer_json(os.path.join(RAIZ, pid, ent["carpeta"], "registro.json"), {})
                    ruta = reg.get("ruta_entrada")
                    if not ruta or not os.path.exists(ruta):
                        return self._error(409, "No se encuentra el video original de esta sesión (se procesó antes de "
                                                "la versión final o se movió). Vuelva a cargarlo como sesión nueva.")
                    jid = encolar(ruta, pid, ej, ent["fecha"], ent.get("origen", "kinesiologo"), {},
                                  ent.get("captura", "archivo"), b.get("estabilizar") or reg.get("estabilizacion") or "auto",
                                  reemplaza=sid)
                    return self._json({"trabajo": jid})
            if partes == ["api", "pacientes"]:
                b = self._cuerpo_json()
                pid = (b.get("id") or "").strip()
                nombre = (b.get("nombre") or "").strip()
                if nombre and not NOMBRE_OK.fullmatch(nombre):
                    return self._error(400, "El nombre solo puede tener letras, espacios, punto, guion o apóstrofo "
                                            "(máximo 60 caracteres).")
                with LOCK:
                    reg = _leer_json(os.path.join(RAIZ, "pacientes.json"), [])
                    existentes = {p["id"] for p in registro_pacientes()}
                    if not pid:                                  # ID automático: P001, P002, …
                        n = 1
                        while f"P{n:03d}" in existentes:
                            n += 1
                        pid = f"P{n:03d}"
                    if not ID_OK.fullmatch(pid):
                        return self._error(400, "El ID solo puede tener letras, números, - o _ (por ejemplo P003). "
                                                "El nombre va en su propio campo.")
                    if pid in existentes:
                        return self._error(409, "Ese ID ya existe")
                    reg.append({"id": pid, "nombre": nombre, "diagnostico": (b.get("diagnostico") or "")[:200],
                                "creado": dt.date.today().isoformat()})
                    _escribir_json(os.path.join(RAIZ, "pacientes.json"), reg)
                return self._json({"ok": True, "id": pid})
            if len(partes) == 3 and partes[:2] == ["api", "pacientes"] and ID_OK.fullmatch(partes[2]):
                b = self._cuerpo_json()
                nombre = (b.get("nombre") or "").strip()
                if nombre and not NOMBRE_OK.fullmatch(nombre):
                    return self._error(400, "Nombre inválido.")
                with LOCK:
                    reg = _leer_json(os.path.join(RAIZ, "pacientes.json"), [])
                    p = next((x for x in reg if x["id"] == partes[2]), None)
                    if p is None:
                        if partes[2] not in {x["id"] for x in registro_pacientes()}:
                            return self._error(404, "paciente no encontrado")
                        p = {"id": partes[2], "creado": None}
                        reg.append(p)
                    if "nombre" in b:
                        p["nombre"] = nombre
                    if "diagnostico" in b:
                        p["diagnostico"] = (b.get("diagnostico") or "")[:200]
                    _escribir_json(os.path.join(RAIZ, "pacientes.json"), reg)
                return self._json({"ok": True})
            if partes == ["api", "notas"]:
                b = self._cuerpo_json()
                for k in ("paciente", "ref", "act"):
                    if not ID_OK.fullmatch(b.get(k, "")) and not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", b.get(k, "")):
                        return self._error(400, f"{k} inválido")
                carpeta = os.path.join(RAIZ, b["paciente"], "comparaciones", f"{b['ref']}__vs__{b['act']}")
                if not os.path.isdir(carpeta):
                    return self._error(404, "Primero genere la comparación")
                with open(os.path.join(carpeta, "observaciones.txt"), "a", encoding="utf-8") as f:
                    f.write(f"[{dt.datetime.now():%Y-%m-%d %H:%M}] {b.get('texto', '').strip()}\n")
                return self._json({"ok": True})
            if len(partes) == 3 and partes[:2] == ["api", "portal"]:
                return self._json(self._editar_portal(partes[2], self._cuerpo_json()))
            return self._error(404, "ruta desconocida")
        except Exception as e:
            traceback.print_exc()
            return self._error(500, f"{type(e).__name__}: {e}")

    # ---- lógica ----
    def _estado(self):
        try:
            import mediapipe
            mp_v = mediapipe.__version__
        except Exception as e:
            mp_v = f"no disponible ({type(e).__name__})"
        return {"version_pipeline": CFG.VERSION_PIPELINE, "mediapipe": mp_v, "aviso": CFG.AVISO_CLINICO,
                "trabajos_en_cola": COLA.qsize(),
                "procesando": [t["id"] for t in TRABAJOS.values() if t["estado"] == "procesando"]}

    def _recibir_video(self, q):
        pid, ej = q.get("paciente", ""), q.get("ejercicio", "")
        if not ID_OK.fullmatch(pid):
            return self._error(400, "ID de paciente inválido")
        if ej != "auto" and ej not in CAT():
            return self._error(400, "Ejercicio desconocido")
        nombre = os.path.basename(q.get("nombre", "video.mp4"))
        ext = os.path.splitext(nombre)[1].lower()
        if ext not in (".mp4", ".mov", ".avi", ".webm", ".mkv"):
            return self._error(400, f"Formato {ext or '(sin extensión)'} no soportado: use MP4, MOV, AVI o "
                                    "una grabación de la cámara (WebM).")
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > MAX_BYTES:
            return self._error(400, "Archivo vacío o mayor a 2 GB")
        # el nombre original (puede tener datos personales) no se conserva: se guarda con fecha + id
        destino = os.path.join(ENTRADAS, pid, f"{dt.datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}{ext}")
        os.makedirs(os.path.dirname(destino), exist_ok=True)
        restante = n
        with open(destino, "wb") as f:
            while restante > 0:
                trozo = self.rfile.read(min(1 << 20, restante))
                if not trozo:
                    break
                f.write(trozo)
                restante -= len(trozo)
        if restante:
            return self._error(400, "La carga se interrumpió")
        conf = json.loads(q.get("conf") or "{}")
        origen = "paciente" if q.get("origen") == "paciente" else "kinesiologo"
        captura = "camara" if q.get("captura") == "camara" else "archivo"
        estab = q.get("estabilizar") if q.get("estabilizar") in ("auto", "siempre", "no") else "auto"
        jid = encolar(os.path.abspath(destino), pid, ej, q.get("fecha") or None, origen, conf, captura, estab)
        return self._json({"trabajo": jid})

    def _comparar(self, q):
        from kinepose import m5_comparador as m5
        pid, ref, act = q.get("paciente", ""), q.get("ref", ""), q.get("act", "")
        r = m5.comparar_sesiones(RAIZ, pid, ref, act)
        r["visor"] = m5.datos_visor(RAIZ, pid, ref, act) if r.get("comparable") else None
        carpeta = os.path.join(RAIZ, pid, "comparaciones", f"{ref}__vs__{act}")
        r["figura"] = "/" + "/".join([RAIZ, pid, "comparaciones", f"{ref}__vs__{act}", "comparacion.png"]) \
            if os.path.exists(os.path.join(carpeta, "comparacion.png")) else None
        r["observaciones"] = open(os.path.join(carpeta, "observaciones.txt"), encoding="utf-8").read() \
            if os.path.exists(os.path.join(carpeta, "observaciones.txt")) else ""
        return r

    def _editar_portal(self, pid, b):
        if not ID_OK.fullmatch(pid):
            raise ValueError("ID inválido")
        with LOCK:
            p = portal(pid)
            claves = [a["clave"] for a in p["asignados"]]
            if b.get("asignar") in CAT():
                pauta = {"clave": b["asignar"],
                         "series": int(b["series"]) if str(b.get("series") or "").isdigit() else None,
                         "repeticiones": int(b["repeticiones"]) if str(b.get("repeticiones") or "").isdigit() else None,
                         "indicaciones": (b.get("indicaciones") or "")[:300]}
                if b["asignar"] in claves:
                    p["asignados"][claves.index(b["asignar"])] = pauta
                else:
                    p["asignados"].append(pauta)
            if b.get("quitar") in claves:
                p["asignados"] = [a for a in p["asignados"] if a["clave"] != b["quitar"]]
            if "compartir" in b:
                s = b["compartir"]
                if b.get("valor") and s not in p["compartidas"]:
                    p["compartidas"].append(s)
                if not b.get("valor") and s in p["compartidas"]:
                    p["compartidas"].remove(s)
            _escribir_json(os.path.join(RAIZ, pid, "portal.json"), p)
        return p

    def _vista_portal(self, pid):
        """Lo que ve el PACIENTE: sus ejercicios asignados, el estado de sus envíos y solo las sesiones
        que el kinesiólogo compartió, en lenguaje simple (sin alertas ni tablas técnicas)."""
        p = portal(pid)
        ses = sesiones(pid)
        cat = CAT()
        ficha = next((x for x in registro_pacientes() if x["id"] == pid), {"id": pid})
        visibles = [{"sesion_id": s["sesion_id"], "fecha": s["fecha"], "ejercicio": s["ejercicio_nombre"],
                     "repeticiones": s["n_repeticiones"], "angulo": s["principal_nombre"],
                     "rango": s.get("rom_ref_deg"),
                     "video": f"/{RAIZ}/{pid}/{s['carpeta'].replace(os.sep, '/')}/video_anotado.mp4"
                     if os.path.exists(os.path.join(RAIZ, pid, s["carpeta"], "video_anotado.mp4")) else None}
                    for s in ses if s["sesion_id"] in p["compartidas"]]
        enviados = [{"fecha": s["fecha"], "ejercicio": s["ejercicio_nombre"],
                     "estado": "Revisado por tu kinesiólogo" if s["sesion_id"] in p["compartidas"] else "En revisión"}
                    for s in ses if s.get("origen") == "paciente"]
        hechos = {s["ejercicio"] for s in ses if s.get("origen") == "paciente"}
        asign = [{**a, "nombre": cat[a["clave"]]["nombre"], "vista": cat[a["clave"]]["vista"],
                  "posicion": cat[a["clave"]]["posicion"], "enviado": a["clave"] in hechos}
                 for a in p["asignados"] if a["clave"] in cat]
        return {"id": pid, "nombre": ficha.get("nombre") or "", "asignados": asign,
                "resultados": visibles, "enviados": enviados}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--puerto", type=int, default=PUERTO)
    ap.add_argument("--sin-navegador", action="store_true")
    a = ap.parse_args()
    threading.Thread(target=_trabajador, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.puerto), Manejador)
    url = f"http://127.0.0.1:{a.puerto}/"
    print(f"KinePose {CFG.VERSION_PIPELINE} · interfaz en {url}  (cierre esta ventana para detener)")
    if not a.sin_navegador:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
