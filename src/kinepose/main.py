"""
KinePose – procesamiento de una sesión desde la línea de comandos (Iteración 1).

Uso:
    python main.py VIDEO --paciente P001 --ejercicio sentadilla [--fecha 2026-11-18] [--salida resultados]
    python main.py --listar-ejercicios
    python main.py --interactivo [VIDEO]     (pregunta lo que falte; lo usa procesar_video.bat)

El usuario solo indica paciente (ID seudónimo), ejercicio y video. No hay umbrales que ajustar:
los parámetros técnicos están en config_kinepose.py y quedan registrados en registro.json.

Nota (Iteración 1): la versión anterior de este archivo importaba funciones que no existían en
m3_pose (estimar_pose_y_angulo, mp_pose, mp_dibujo), por lo que no se podía ejecutar, y además
usaba un umbral de binarización fijo (100) para M2. Se reemplazó por esta interfaz delgada sobre
pipeline_kinepose.procesar_sesion, que es el mismo motor que usará la interfaz web.
"""
import argparse
import os
import sys

from kinepose import config_kinepose as CFG
from kinepose import catalogo


def main(argv=None):
    ap = argparse.ArgumentParser(description="Procesa un video de ejercicio con KinePose.")
    ap.add_argument("video", nargs="?")
    ap.add_argument("--paciente", help="ID seudónimo del paciente (p. ej. P001); no usar nombres")
    ap.add_argument("--ejercicio", help="clave del catálogo (ver --listar-ejercicios) o 'auto' para detectarlo")
    ap.add_argument("--fecha", default=None, help="fecha de la sesión AAAA-MM-DD (por defecto hoy)")
    ap.add_argument("--salida", default="resultados")
    ap.add_argument("--sin-video", action="store_true", help="no generar el video anotado (más rápido)")
    ap.add_argument("--max-segundos", type=float, default=None, help="solo pruebas: procesa el inicio del video")
    ap.add_argument("--estabilizar", choices=["auto", "siempre", "no"], default="auto",
                    help="estabilización 2D de cámara (por defecto solo si la cámara se movió)")
    ap.add_argument("--listar-ejercicios", action="store_true")
    ap.add_argument("--interactivo", action="store_true", help="pregunta video, paciente y ejercicio si faltan")
    a = ap.parse_args(argv)
    if a.interactivo:
        _preguntar_faltantes(a)

    if a.listar_ejercicios:
        for k, e in catalogo.todos(a.salida).items():
            print(f"{k:30s} {e['nombre']} · vista {e['vista']} · ángulos {', '.join(e['angulos'])} · {e['estado']}")
        print(f"{'auto':30s} detectar automáticamente (sugerencia que confirma el kinesiólogo)")
        return 0
    if not (a.video and a.paciente and a.ejercicio):
        ap.error("se requieren VIDEO, --paciente y --ejercicio")

    from kinepose.pipeline_kinepose import ErrorKinePose, procesar_sesion
    avance = lambda p: print(f"\r  Procesando... {p * 100:3.0f} %", end="", flush=True)
    try:
        r = procesar_sesion(a.video, a.paciente, a.ejercicio, a.fecha, a.salida,
                            generar_video=not a.sin_video, max_segundos=a.max_segundos, progreso=avance,
                            estabilizar=a.estabilizar)
    except ErrorKinePose as e:
        print(f"\n[{e.codigo}] {e}", file=sys.stdout if a.interactivo else sys.stderr)
        return 2
    except Exception:
        if not a.interactivo:
            raise
        import traceback
        print("\n[ERROR INESPERADO] Copie este mensaje y envíelo al equipo de desarrollo:")
        traceback.print_exc(file=sys.stdout)
        return 3
    with open(os.path.join(r["carpeta"], "resumen.txt"), encoding="utf-8") as f:
        print("\n\n" + f.read())
    print(f"Resultados en: {os.path.abspath(r['carpeta'])}")
    if a.interactivo and sys.platform == "win32":
        os.startfile(os.path.abspath(r["carpeta"]))      # abre la carpeta en el Explorador
    return 0


def _preguntar_faltantes(a):
    """Modo para usuarios sin conocimientos técnicos: solo se pide video, ID y ejercicio."""
    if not a.video:
        a.video = input("Ruta del video (puede arrastrar el archivo a esta ventana): ").strip()
    a.video = a.video.strip().strip('"')
    while not a.paciente:
        a.paciente = input("ID seudónimo del paciente (ej. P001, sin nombres): ").strip()
    if not a.ejercicio:
        cat = catalogo.todos(a.salida)
        claves = list(cat) + ["auto"]
        print("Ejercicios disponibles:")
        for i, k in enumerate(claves, 1):
            print(f"  {i}. {cat[k]['nombre'] if k in cat else 'Detectar automáticamente'}")
        while not a.ejercicio:
            op = input("Número del ejercicio: ").strip()
            if op.isdigit() and 1 <= int(op) <= len(claves):
                a.ejercicio = claves[int(op) - 1]
    while not a.fecha:
        f = input("Fecha de la sesión AAAA-MM-DD (Enter = hoy): ").strip()
        if not f:
            break
        try:
            import datetime
            a.fecha = datetime.date.fromisoformat(f).isoformat()
        except ValueError:
            print("  Fecha inválida, use por ejemplo 2026-11-23.")


if __name__ == "__main__":
    sys.exit(main())
