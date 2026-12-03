"""
KinePose · Catálogo de ejercicios (Iteración 6).

- Los ejercicios base viven en config_kinepose.py (EJERCICIOS y EJERCICIOS_GENERICOS).
- Lo que decide el kinesiólogo (nombre clínico validado de un ejercicio provisional, ejercicios nuevos que
  crea desde la interfaz) se guarda como DATO en <raiz>/ejercicios.json, nunca en el código.
- Un ejercicio nuevo se define con lo mínimo que entiende un kinesiólogo: nombre, articulación principal,
  plano de grabación y posición. Los ángulos a medir y los segmentos para validar proporciones se derivan
  de la articulación principal.
"""
from __future__ import annotations

import copy
import json
import os
import re
import threading
import unicodedata

from kinepose import config_kinepose as CFG

_LOCK = threading.Lock()
ARTICULACIONES = tuple(CFG.DEF_ANGULOS)          # rodilla, cadera, tronco, hombro, codo
ANGULOS_POR_PRINCIPAL = {
    "rodilla": ["rodilla", "cadera", "tronco"],
    "cadera": ["cadera", "rodilla", "tronco"],
    "tronco": ["tronco", "cadera"],
    "hombro": ["hombro", "codo", "tronco"],
    "codo": ["codo", "hombro"],
}
SEGMENTOS_POR_PRINCIPAL = {"rodilla": ["pierna"], "cadera": ["pierna"], "tronco": [], "hombro": ["brazo"],
                           "codo": ["brazo"]}


def _ruta(raiz: str) -> str:
    return os.path.join(raiz, "ejercicios.json")


def _leer(raiz: str) -> dict:
    try:
        with open(_ruta(raiz), encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        d = {}
    d.setdefault("ajustes", {})
    d.setdefault("personalizados", {})
    return d


def _escribir(raiz: str, d: dict) -> None:
    os.makedirs(raiz, exist_ok=True)
    tmp = _ruta(raiz) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    os.replace(tmp, _ruta(raiz))


def todos(raiz: str) -> dict:
    """Catálogo completo: base + genéricos + personalizados, con los ajustes del kinesiólogo aplicados.
    Cada entrada lleva `origen` (base/generico/personalizado) y `estado` (validado/pendiente)."""
    d = _leer(raiz)
    out = {}
    for origen, fuente in (("base", CFG.EJERCICIOS), ("generico", CFG.EJERCICIOS_GENERICOS),
                           ("personalizado", d["personalizados"])):
        for k, v in fuente.items():
            e = copy.deepcopy(v)
            e["origen"] = origen
            aj = d["ajustes"].get(k, {})
            if aj.get("nombre"):
                e["nombre"] = aj["nombre"]
            validado = aj.get("validado", origen == "personalizado" or not e.get("provisional"))
            e["estado"] = "validado" if validado else "pendiente"
            e["oculto"] = bool(aj.get("oculto", False))
            out[k] = e
    return out


def obtener(raiz: str, clave: str) -> dict:
    cat = todos(raiz)
    if clave not in cat:
        raise KeyError(f"Ejercicio desconocido: {clave}")
    return cat[clave]


def _slug(texto: str) -> str:
    t = unicodedata.normalize("NFKD", texto).encode("ascii", "ignore").decode().lower()
    t = re.sub(r"[^a-z0-9]+", "_", t).strip("_")
    return t[:40] or "ejercicio"


def crear(raiz: str, nombre: str, principal: str, vista: str = "lateral", posicion: str = "de_pie",
          lateralidad: str = "lado_visible") -> str:
    """Crea un ejercicio personalizado y devuelve su clave."""
    nombre = (nombre or "").strip()
    if not 3 <= len(nombre) <= 80:
        raise ValueError("El nombre debe tener entre 3 y 80 caracteres.")
    if principal not in ARTICULACIONES:
        raise ValueError(f"Articulación principal inválida: {principal}")
    if vista not in ("lateral", "frontal") or posicion not in ("de_pie", "decubito") or \
            lateralidad not in ("lado_visible", "bilateral"):
        raise ValueError("Vista, posición o lateralidad inválidas.")
    with _LOCK:
        d = _leer(raiz)
        existentes = set(CFG.EJERCICIOS) | set(CFG.EJERCICIOS_GENERICOS) | set(d["personalizados"])
        base = clave = _slug(nombre)
        n = 2
        while clave in existentes or clave in ("auto",):
            clave = f"{base}_{n}"
            n += 1
        d["personalizados"][clave] = {
            "nombre": nombre, "vista": vista, "posicion": posicion, "lateralidad": lateralidad,
            "angulos": list(ANGULOS_POR_PRINCIPAL[principal]), "principal": principal,
            "segmentos": list(SEGMENTOS_POR_PRINCIPAL[principal]),
        }
        _escribir(raiz, d)
    return clave


def validar(raiz: str, clave: str, nombre: str | None = None) -> dict:
    """El kinesiólogo confirma (y opcionalmente renombra) un ejercicio: queda «validado»."""
    with _LOCK:
        if clave not in todos(raiz):
            raise KeyError(clave)
        d = _leer(raiz)
        aj = d["ajustes"].setdefault(clave, {})
        if nombre is not None:
            nombre = nombre.strip()
            if not 3 <= len(nombre) <= 80:
                raise ValueError("El nombre debe tener entre 3 y 80 caracteres.")
            aj["nombre"] = nombre
        aj["validado"] = True
        _escribir(raiz, d)
    return obtener(raiz, clave)


def elegir_para_deteccion(raiz: str, principal: str, posicion: str, vista: str, patron: str | None = None) -> str:
    """Ejercicio del catálogo que mejor calza con lo detectado. Orden de preferencia:
    1. el patrón reconocido (p. ej. sentadilla: rodilla y cadera juntas de pie);
    2. misma articulación principal, postura y vista;
    3. acostado: un ejercicio acostado que mida esa articulación (p. ej. colchoneta: cadera y rodilla);
    4. si nada calza: el ejercicio genérico de esa articulación.
    La sentadilla solo se elige por su patrón, no por «rodilla de pie» a secas."""
    cat = {k: v for k, v in todos(raiz).items() if not v["oculto"]}
    if patron and patron in cat:
        return patron
    gen = {"rodilla": "flexion_rodilla", "cadera": "flexion_cadera", "hombro": "elevacion_hombro",
           "codo": "flexion_codo", "tronco": "inclinacion_tronco"}[principal]
    base = {k: v for k, v in cat.items() if v["origen"] != "generico" and k != "sentadilla"}
    cand = [k for k, v in base.items() if v["principal"] == principal and v["posicion"] == posicion
            and v["vista"] == vista]
    if cand:
        return cand[0]
    if posicion == "decubito":
        cand = [k for k, v in base.items() if v["posicion"] == "decubito" and principal in v["angulos"]]
        if cand:
            return ([k for k in cand if base[k]["vista"] == vista] or cand)[0]
    return gen
