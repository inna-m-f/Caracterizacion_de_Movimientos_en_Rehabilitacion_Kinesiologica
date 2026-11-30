"""Evaluación comparativa (Punto de Control Etapa 3): pipeline SIN vs CON estabilización 2D.

Uso:
    python scripts/evaluar_estabilizacion.py --muestra data/raw_sample/ --salida data/eval_estabilizacion
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kinepose.config import VALID_VIDEO_EXTENSIONS  # noqa: E402
from kinepose.pipeline.runner import analizar_sesion_video  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Compara métricas del pipeline sin y con estabilización 2D.")
    parser.add_argument("--muestra", required=True, help="Carpeta con videos de muestra")
    parser.add_argument("--salida", default="data/eval_estabilizacion", help="Carpeta de resultados")
    parser.add_argument("--angulo", default="rodilla", help="Ángulo principal a evaluar")
    args = parser.parse_args()

    muestra_dir = Path(args.muestra)
    out_dir = Path(args.salida)
    out_dir.mkdir(parents=True, exist_ok=True)

    videos = sorted(p for p in muestra_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_VIDEO_EXTENSIONS)
    if not videos:
        raise SystemExit(f"No se encontraron videos en {muestra_dir}")

    resultados: list[dict] = []
    for vid in videos:
        print(f"\n>>> Evaluando: {vid.name}")
        sin = analizar_sesion_video(
            vid,
            out_dir / vid.stem / "sin_estab",
            primary_angle=args.angulo,
            stabilize_mode="off",
            render_video=False,
        )
        con = analizar_sesion_video(
            vid,
            out_dir / vid.stem / "con_estab",
            primary_angle=args.angulo,
            stabilize_mode="always",
            render_video=False,
        )
        fila = {
            "video": vid.name,
            "fps": round(sin["info"]["fps"], 1),
            "duracion_s": round(sin["info"]["duracion_s"], 1),
            "p95_antes_pct": round(con["estabilizacion"]["desp_p95_before_pct"], 3),
            "p95_despues_pct": round(con["estabilizacion"]["desp_p95_after_pct"], 3),
            "reduccion_camara_pct": con["estabilizacion"]["reduction_pct"],
            "pose_sin_pct": sin["cuadros_con_pose_pct"],
            "pose_con_pct": con["cuadros_con_pose_pct"],
            "desc_anat_sin_pct": sin["cuadros_descartados_por_anatomia_pct"],
            "desc_anat_con_pct": con["cuadros_descartados_por_anatomia_pct"],
            "jitter_sin_deg": sin["jitter_crudo_deg"],
            "jitter_con_deg": con["jitter_crudo_deg"],
            "reps_sin": len(sin["repeticiones"]),
            "reps_con": len(con["repeticiones"]),
            "tiempo_estab_s": con["estabilizacion"]["elapsed_s"],
        }
        resultados.append(fila)
        print(
            f"  Cam p95: {fila['p95_antes_pct']}% -> {fila['p95_despues_pct']}% ({fila['reduccion_camara_pct']:+.1f}%) | "
            f"Pose: {fila['pose_sin_pct']}% -> {fila['pose_con_pct']}% | "
            f"Jitter: {fila['jitter_sin_deg']}° -> {fila['jitter_con_deg']}° | "
            f"Reps: {fila['reps_sin']} -> {fila['reps_con']}"
        )

    resumen_path = out_dir / "resumen_estabilizacion.json"
    resumen_path.write_text(json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResumen guardado en {resumen_path}")


if __name__ == "__main__":
    main()
