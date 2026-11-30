"""Rutas API REST para carga de videos, procesamiento en segundo plano y sesiones."""
from __future__ import annotations

import shutil
import uuid
from datetime import date
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

from kinepose.config import VALID_VIDEO_EXTENSIONS
from kinepose.pipeline.acquisition import cargar_video, estimar_movimiento_camara, verificar_protocolo_captura
from kinepose.pipeline.runner import analizar_sesion_video
from kinepose.schemas import JobStatus, SessionProcessRequest, SessionRecord, SessionUpdate

router = APIRouter(prefix="/api", tags=["sessions"])


@router.get("/sessions", response_model=list[SessionRecord])
def list_sessions(request: Request, patient_id: str | None = None):
    return request.app.state.repo.list_sessions(patient_id=patient_id)


@router.get("/sessions/{session_id}", response_model=SessionRecord)
def get_session(request: Request, session_id: str):
    session = request.app.state.repo.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Sesión no encontrada")
    return session


@router.patch("/sessions/{session_id}", response_model=SessionRecord)
def update_session(request: Request, session_id: str, body: SessionUpdate):
    repo = request.app.state.repo
    if not repo.get_session(session_id):
        raise HTTPException(status_code=404, detail="Sesión no encontrada")
    if body.exercise_id and not repo.get_exercise(body.exercise_id):
        raise HTTPException(status_code=404, detail="Ejercicio no encontrado")
    return repo.update_session(session_id, exercise_id=body.exercise_id, recorded_date=body.recorded_date)


@router.delete("/sessions/{session_id}", status_code=204)
def delete_session(request: Request, session_id: str):
    repo = request.app.state.repo
    settings = request.app.state.settings
    session = repo.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Sesión no encontrada")
    repo.delete_session(session_id)
    shutil.rmtree(settings.sessions_dir / session_id, ignore_errors=True)


@router.post("/sessions/upload", response_model=SessionRecord, status_code=201)
async def upload_session_video(
    request: Request,
    patient_id: str = Form(...),
    exercise_id: str = Form("auto"),
    recorded_date: str = Form(default_factory=lambda: date.today().isoformat()),
    file: UploadFile = File(...),
):
    repo = request.app.state.repo
    settings = request.app.state.settings

    patient = repo.get_patient(patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Paciente no encontrado")
    if exercise_id != "auto" and not repo.get_exercise(exercise_id):
        raise HTTPException(status_code=404, detail="Ejercicio no encontrado")

    orig_name = file.filename or "video.mp4"
    ext = Path(orig_name).suffix.lower()
    if ext not in VALID_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Formato no soportado ({ext}). Usa {', '.join(sorted(VALID_VIDEO_EXTENSIONS))}.",
        )

    dest_dir = settings.videos_dir / patient.first_name / exercise_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    saved_path = dest_dir / f"{recorded_date}_{uuid.uuid4().hex[:6]}{ext}"

    with saved_path.open("wb") as out_fh:
        shutil.copyfileobj(file.file, out_fh)

    try:
        metadata = cargar_video(saved_path)
        protocol = verificar_protocolo_captura(metadata, settings.protocol)
        camera = estimar_movimiento_camara(saved_path)
    except ValueError as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return repo.create_session(
        patient_id=patient_id,
        exercise_id=exercise_id,
        recorded_date=recorded_date,
        original_filename=orig_name,
        video_path=str(saved_path),
        metadata=metadata,
        protocol=protocol,
        camera_motion=camera,
    )


@router.post("/sessions/from-sample", response_model=SessionRecord, status_code=201)
def create_session_from_sample(
    request: Request,
    patient_id: str = Form(...),
    exercise_id: str = Form("auto"),
    sample_name: str = Form("sentadilla_sesion1.mp4"),
    recorded_date: str = Form(default_factory=lambda: date.today().isoformat()),
):
    """Permite probar el flujo inmediatamente con un video de ejemplo incluido en el proyecto."""
    repo = request.app.state.repo
    settings = request.app.state.settings
    patient = repo.get_patient(patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Paciente no encontrado")

    allowed = {
        "sentadilla_sesion1.mp4": settings.repo_root / "sentadilla_sesion1.mp4",
        "sentadilla_sesion2.mp4": settings.repo_root / "sentadilla_sesion2.mp4",
    }
    src = allowed.get(sample_name)
    if not src or not src.exists():
        raise HTTPException(status_code=404, detail="Video de ejemplo no disponible")

    dest_dir = settings.videos_dir / patient.first_name / exercise_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    saved_path = dest_dir / f"{recorded_date}_{uuid.uuid4().hex[:6]}.mp4"
    shutil.copy2(src, saved_path)

    metadata = cargar_video(saved_path)
    protocol = verificar_protocolo_captura(metadata, settings.protocol)
    camera = estimar_movimiento_camara(saved_path)

    return repo.create_session(
        patient_id=patient_id,
        exercise_id=exercise_id,
        recorded_date=recorded_date,
        original_filename=sample_name,
        video_path=str(saved_path),
        metadata=metadata,
        protocol=protocol,
        camera_motion=camera,
    )


@router.post("/sessions/{session_id}/process", response_model=JobStatus, status_code=202)
def process_session(request: Request, session_id: str, body: SessionProcessRequest):
    repo = request.app.state.repo
    settings = request.app.state.settings
    jobs = request.app.state.jobs

    session = repo.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Sesión no encontrada")
    is_auto = session.exercise_id == "auto"
    exercise = None if is_auto else repo.get_exercise(session.exercise_id)

    primary_angle = body.primary_angle or ("auto" if is_auto else (exercise.primary_angle if exercise else "auto"))
    extra_angles = body.extra_angles or (None if is_auto else (exercise.extra_angles if exercise else None))
    rotation = body.rotation or (exercise.default_rotation if exercise else None)

    if body.checklist is not None:
        repo.update_session_status(session_id, status="processing", checklist=body.checklist.model_dump())
    else:
        repo.update_session_status(session_id, status="processing")

    out_dir = settings.sessions_dir / session_id

    def _run(progress_cb) -> None:
        try:
            reporte = analizar_sesion_video(
                session.video_path,
                out_dir,
                primary_angle=primary_angle,
                extra_angles=extra_angles,
                side=body.side,
                rotation=rotation,
                static_mode=body.static_mode,
                prominence=body.prominence,
                stabilize_mode=body.stabilize_mode,
                stabilize_cfg=settings.stabilization,
                segmentation_preset=body.segmentation_preset,
                exercise_label=exercise.name if exercise else None,
                render_video=True,
                progress_cb=progress_cb,
            )
            arts = reporte["artefactos"]
            resolved_ex_id = session.exercise_id
            if is_auto:
                auto_cls = reporte.get("clasificacion_automatica") or {}
                sug_id = auto_cls.get("suggested_exercise_id", "sin_clasificar")
                sug_name = auto_cls.get("suggested_exercise_name", "Sin clasificar")
                sug_ang = auto_cls.get("primary_angle", "rodilla")
                repo.ensure_exercise(sug_id, sug_name, primary_angle=sug_ang, verified=False)
                resolved_ex_id = sug_id

            repo.update_session_status(
                session_id,
                status="completed",
                exercise_id=resolved_ex_id,
                stabilized_video_path=arts.get("video_estabilizado_mp4"),
                annotated_video_path=arts.get("video_anotado_mp4"),
                plot_path=arts.get("grafico_png"),
                series_path=arts.get("series_npz"),
                stabilization=reporte.get("estabilizacion", {}),
                metrics=reporte,
            )
        except Exception as exc:
            repo.update_session_status(session_id, status="failed", error_message=str(exc))
            raise

    return jobs.submit(session_id, _run)


@router.get("/jobs/{job_id}", response_model=JobStatus)
def get_job_status(request: Request, job_id: str):
    job = request.app.state.jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Trabajo no encontrado")
    return job


@router.get("/sessions/{session_id}/media/{kind}")
def get_session_media(request: Request, session_id: str, kind: str):
    """Sirve video original, estabilizado, anotado, gráfico PNG o silueta PDI de la sesión."""
    session = request.app.state.repo.get_session(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Sesión no encontrada")
    seg_path = (session.metrics or {}).get("artefactos", {}).get("segmentacion_png")
    mapping = {
        "original": (session.video_path, "video/mp4"),
        "stabilized": (session.stabilized_video_path, "video/mp4"),
        "annotated": (session.annotated_video_path, "video/mp4"),
        "plot": (session.plot_path, "image/png"),
        "segmentation": (seg_path, "image/png"),
    }
    if kind not in mapping:
        raise HTTPException(status_code=400, detail="Tipo de recurso inválido")
    path_str, media_type = mapping[kind]
    if not path_str or not Path(path_str).exists():
        raise HTTPException(status_code=404, detail="Archivo aún no disponible")
    return FileResponse(path_str, media_type=media_type)
