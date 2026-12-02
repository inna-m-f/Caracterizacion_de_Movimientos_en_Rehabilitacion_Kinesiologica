"""
KinePose · M5 · comparar dos sesiones ya procesadas del mismo paciente (Iteración 3).

    python comparar_sesiones.py --paciente P002 --listar
    python comparar_sesiones.py --paciente P002 --ref 20261118_aro_frontal_004049d0 --act 20261118_aro_frontal_36b4aebd
    python comparar_sesiones.py --interactivo          (lo usa comparar_sesiones.bat)

Salida: resultados/<paciente>/comparaciones/<ref>__vs__<act>/ (comparacion.png, comparacion.json, resumen.txt)
"""
import argparse
import os
import sys

from kinepose import config_kinepose as CFG
from kinepose import catalogo
from kinepose import m5_comparador as m5


def _elegir(opciones, texto):
    while True:
        op = input(texto).strip()
        if op.isdigit() and 1 <= int(op) <= len(opciones):
            return opciones[int(op) - 1]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Compara dos sesiones procesadas del mismo paciente.")
    ap.add_argument("--paciente")
    ap.add_argument("--ref", help="ID de la sesión de referencia (anterior)")
    ap.add_argument("--act", help="ID de la sesión actual")
    ap.add_argument("--listar", action="store_true")
    ap.add_argument("--raiz", default="resultados")
    ap.add_argument("--interactivo", action="store_true")
    a = ap.parse_args(argv)

    if a.interactivo and not a.paciente:
        pacientes = sorted(d for d in os.listdir(a.raiz) if os.path.exists(os.path.join(a.raiz, d, "sesiones.json")))
        if not pacientes:
            print("No hay sesiones procesadas. Use primero procesar_video.bat.")
            return 1
        print("Pacientes con sesiones:")
        for i, p in enumerate(pacientes, 1):
            print(f"  {i}. {p} ({len(m5.listar_sesiones(a.raiz, p))} sesiones)")
        a.paciente = _elegir(pacientes, "Número del paciente: ")
    if not a.paciente:
        ap.error("falta --paciente")
    sesiones = m5.listar_sesiones(a.raiz, a.paciente)
    if a.listar or (a.interactivo and not (a.ref and a.act)):
        print(f"\nSesiones de {a.paciente}:")
        for i, s in enumerate(sesiones, 1):
            nombre = catalogo.todos(a.raiz).get(s["ejercicio"], {}).get("nombre", s["ejercicio"])
            print(f"  {i}. {s['fecha']} · {nombre} · {s['sesion_id']}")
        if a.listar:
            return 0
    if a.interactivo and not (a.ref and a.act):
        if len(sesiones) < 2:
            print("Este paciente tiene menos de dos sesiones.")
            return 1
        a.ref = _elegir(sesiones, "Número de la sesión de REFERENCIA (la anterior): ")["sesion_id"]
        a.act = _elegir(sesiones, "Número de la sesión ACTUAL (la que se compara): ")["sesion_id"]
    if not (a.ref and a.act):
        ap.error("faltan --ref y --act")
    try:
        r = m5.comparar_sesiones(a.raiz, a.paciente, a.ref, a.act)
    except m5.ErrorComparacion as e:
        print(f"[ERROR] {e}")
        return 2
    carpeta = os.path.join(a.raiz, a.paciente, "comparaciones", f"{a.ref}__vs__{a.act}")
    with open(os.path.join(carpeta, "resumen.txt"), encoding="utf-8") as f:
        print("\n" + f.read())
    print(f"Resultados en: {os.path.abspath(carpeta)}")
    if a.interactivo and sys.platform == "win32":
        os.startfile(os.path.abspath(carpeta))
    return 0 if r["comparable"] else 3


if __name__ == "__main__":
    sys.exit(main())
