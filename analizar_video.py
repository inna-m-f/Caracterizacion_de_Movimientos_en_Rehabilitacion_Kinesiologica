"""CLI compatible para analizar un video individual usando el pipeline modular `kinepose`.

Uso:
    python analizar_video.py VIDEO --angulo rodilla --estabilizar auto --salida salida/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from kinepose.pipeline.runner import analizar_sesion_video  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Pipeline KinePose M1 -> Estabilización -> M2 -> M3 -> M4.")
    ap.add_argument("video", help="Ruta al archivo de video (.mp4, .mov, .avi)")
    ap.add_argument("--rotacion", default=None, choices=[None, "cw", "ccw"])
    ap.add_argument("--angulo", default="rodilla")
    ap.add_argument("--extra", nargs="*", default=["cadera", "tronco"])
    ap.add_argument("--lado", default=None, choices=[None, "izq", "der"])
    ap.add_argument("--prominencia", type=float, default=10.0)
    ap.add_argument("--estatico", action="store_true", help="Detección cuadro a cuadro sin tracking de MediaPipe")
    ap.add_argument("--estabilizar", default="auto", choices=["auto", "always", "off"])
    ap.add_argument("--ejercicio", default=None, help="Nombre del ejercicio para el panel")
    ap.add_argument("--salida", default="salida")
    ap.add_argument("--sin-video", action="store_true", help="Omitir renderizado de video anotado")
    a = ap.parse_args()

    reporte = analizar_sesion_video(
        a.video,
        a.salida,
        primary_angle=a.angulo,
        extra_angles=a.extra,
        side=a.lado,
        rotation=a.rotacion,
        static_mode=a.estatico,
        prominence=a.prominencia,
        stabilize_mode=a.estabilizar,
        exercise_label=a.ejercicio,
        render_video=not a.sin_video,
    )
    print(
        json.dumps(
            {
                "video": reporte["video"],
                "lado": reporte["lado"],
                "estabilizado": reporte["estabilizacion"]["applied"],
                "cuadros_con_pose_pct": reporte["cuadros_con_pose_pct"],
                "cuadros_descartados_por_anatomia_pct": reporte["cuadros_descartados_por_anatomia_pct"],
                "rom_principal_deg": reporte["rom_principal_deg"],
                "n_repeticiones": len(reporte["repeticiones"]),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
