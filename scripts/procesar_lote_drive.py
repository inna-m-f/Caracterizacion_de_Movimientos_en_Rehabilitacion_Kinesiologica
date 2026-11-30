"""Procesa un lote curado de videos reales de VIDEOS-PDI con estabilización + tracking MediaPipe,
registra las sesiones en data/kinepose.db y sube los videos trackeados/anotados (H.264) a Drive.

Uso:
    python scripts/procesar_lote_drive.py
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kinepose.config import Settings  # noqa: E402
from kinepose.pipeline.acquisition import (  # noqa: E402
    cargar_video,
    estimar_movimiento_camara,
    verificar_protocolo_captura,
)
from kinepose.pipeline.runner import analizar_sesion_video  # noqa: E402
from kinepose.storage.repository import KinePoseRepository  # noqa: E402

KP_FOLDER_ID = "1GftRv6uZfvnnvaoRM95RBHHJ_624NnrS"

# Lote representativo: cubre Trinidad, Bryan, Vicente (múltiples sesiones para comparar) y clips cortados
BATCH_SPECS = [
    {
        "patient": "Trinidad",
        "exercise": "movimiento_1",
        "date": "2026-11-18",
        "filename": "trinidad_mov1_sirve.mp4",
        "drive_id": "15N9Sf7V7t4w2_n1RVzALMy7V1pgdVqCM",
        "local_hint": "data/raw_sample/trinidad_mov1_sirve.mp4",
    },
    {
        "patient": "Bryan",
        "exercise": "movimiento_1",
        "date": "2026-11-18",
        "filename": "bryan_mov1_dia2.mp4",
        "drive_id": "1x4EgamwoGhkJa50UBEWrMNEaUZl28LTg",
        "local_hint": "data/raw_sample/bryan_mov1_dia2.mp4",
    },
    {
        "patient": "Bryan",
        "exercise": "movimiento_2",
        "date": "2026-11-23",
        "filename": "segundo_movimiento_bryan.mp4",
        "drive_id": "1PQN9OgV8PaoX1L3V38yrNLzt219NMX4p",
        "local_hint": "data/raw_sample/segundo_movimiento_bryan.mp4",
    },
    {
        "patient": "Vicente",
        "exercise": "movimiento_3",
        "date": "2026-11-18",
        "filename": "cortado_20261123_150826.mp4",
        "drive_id": "1DEsT8uYnEzu4hGLS_eyfhaJ2HclVsFwt",
        "local_hint": "data/raw_sample/cortado_20261123_150826.mp4",
    },
    {
        "patient": "Vicente",
        "exercise": "movimiento_3",
        "date": "2026-11-23",
        "filename": "cortado_20261123_151307.mp4",
        "drive_id": "1cstqKZlilN_tjVTogP2gBTtpCNdv8vV6",
        "local_hint": "data/raw_sample/cortado_20261123_151307.mp4",
    },
    {
        "patient": "Trinidad",
        "exercise": "sentadilla",
        "date": "2026-11-16",
        "filename": "20261116_155441.mp4",
        "drive_id": "1HsjiEjjxgrtKmTSTbBxLf2VJYCP7zJHt",
        "local_hint": "data/raw_sample/20261116_155441.mp4",
    },
]


def _run_gdrive(args: list[str]) -> str:
    proc = subprocess.run(["gdrive"] + args, capture_output=True, text=True, check=True)
    return proc.stdout.strip()


def _ensure_drive_subfolder(name: str, parent_id: str) -> str:
    ls_out = _run_gdrive(["readonly", "ls", parent_id, "--max", "50", "--json"])
    items = json.loads(ls_out)
    files = items if isinstance(items, list) else items.get("files", [])
    for it in files:
        if (it.get("name") or it.get("Name")) == name and "folder" in (it.get("mimeType") or it.get("Type") or "").lower():
            return it.get("id") or it.get("ID")
    out = _run_gdrive(["mutate", "mkdir", name, "--parent", parent_id])
    m = re.search(r"ID:\s*([A-Za-z0-9_-]+)", out)
    if not m:
        raise RuntimeError(f"No se pudo obtener ID de carpeta creada: {out}")
    return m.group(1)


def main() -> None:
    settings = Settings.from_env()
    settings.ensure_directories()
    repo = KinePoseRepository(settings.db_path)

    patients_by_name = {p.first_name: p.id for p in repo.list_patients()}
    existing_sessions = repo.list_sessions()
    existing_keys = {(s.patient_id, s.original_filename) for s in existing_sessions}

    tracked_folder_id = _ensure_drive_subfolder("trackeados", KP_FOLDER_ID)
    print(f"Carpeta Drive trackeados ID: {tracked_folder_id}")

    summary = []
    for spec in BATCH_SPECS:
        local_src = settings.repo_root / spec["local_hint"]
        local_src.parent.mkdir(parents=True, exist_ok=True)
        if not local_src.exists():
            print(f"Descargando {spec['filename']} desde Drive...")
            _run_gdrive(["readonly", "download", spec["drive_id"], "--out", str(local_src)])

        pid = patients_by_name[spec["patient"]]
        dest_dir = settings.videos_dir / spec["patient"] / spec["exercise"]
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_video = dest_dir / f"{spec['date']}_{spec['filename']}"
        if not dest_video.exists():
            shutil.copy2(local_src, dest_video)

        if (pid, spec["filename"]) in existing_keys:
            print(f"Ya existe sesión para {spec['patient']} / {spec['filename']}, omitiendo registro duplicado.")
            continue

        info = cargar_video(dest_video)
        proto = verificar_protocolo_captura(info, settings.protocol)
        cam = estimar_movimiento_camara(dest_video)

        ses = repo.create_session(
            patient_id=pid,
            exercise_id=spec["exercise"],
            recorded_date=spec["date"],
            original_filename=spec["filename"],
            video_path=str(dest_video),
            metadata=info,
            protocol=proto,
            camera_motion=cam,
            checklist={
                "sagittal_plane": True,
                "full_body_visible": True,
                "fixed_distance_25m": True,
                "clear_background": True,
                "even_lighting": True,
            },
        )
        print(f"\n>>> Procesando {ses.id}: {spec['patient']} · {spec['exercise']} · {spec['filename']}")
        ex = repo.get_exercise(spec["exercise"])
        reporte = analizar_sesion_video(
            dest_video,
            settings.sessions_dir / ses.id,
            primary_angle=ex.primary_angle if ex else "rodilla",
            extra_angles=ex.extra_angles if ex else ["cadera", "tronco"],
            stabilize_mode="auto",
            stabilize_cfg=settings.stabilization,
            segmentation_preset="auto",
            exercise_label=f"{spec['patient']} · {ex.name if ex else spec['exercise']}",
            render_video=True,
        )
        arts = reporte["artefactos"]
        repo.update_session_status(
            ses.id,
            status="completed",
            stabilized_video_path=arts.get("video_estabilizado_mp4"),
            annotated_video_path=arts.get("video_anotado_mp4"),
            plot_path=arts.get("grafico_png"),
            series_path=arts.get("series_npz"),
            stabilization=reporte.get("estabilizacion", {}),
            metrics=reporte,
        )

        # Subir video trackeado/anotado (H.264) a Drive
        annotated = arts.get("video_anotado_mp4")
        drive_upload_out = ""
        if annotated and Path(annotated).exists():
            upload_name = Path(annotated).with_name(f"trackeado_{spec['patient']}_{spec['exercise']}_{spec['date']}_{Path(spec['filename']).stem}.mp4")
            shutil.copy2(annotated, upload_name)
            drive_upload_out = _run_gdrive(["mutate", "upload", str(upload_name), "--parent", tracked_folder_id])
            upload_name.unlink(missing_ok=True)
            print(f"  Subido a Drive: {drive_upload_out}")

        summary.append(
            {
                "session_id": ses.id,
                "patient": spec["patient"],
                "exercise": spec["exercise"],
                "file": spec["filename"],
                "stabilized": reporte["estabilizacion"]["applied"],
                "rom_deg": reporte["rom_principal_deg"],
                "reps": len(reporte["repeticiones"]),
                "pose_pct": reporte["cuadros_con_pose_pct"],
                "drive_upload": drive_upload_out,
            }
        )

    out_summary = settings.data_dir / "lote_procesado_resumen.json"
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nLote completado. Resumen en {out_summary}")


if __name__ == "__main__":
    main()
