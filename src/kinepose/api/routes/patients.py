"""Rutas API REST para pacientes y catálogo de ejercicios."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from kinepose.schemas import ExerciseCreate, ExerciseDefinition, ExerciseUpdate, PatientCreate, PatientRecord

router = APIRouter(prefix="/api", tags=["patients"])


@router.get("/patients", response_model=list[PatientRecord])
def list_patients(request: Request, q: str | None = None):
    return request.app.state.repo.list_patients(query=q)


@router.post("/patients", response_model=PatientRecord, status_code=201)
def create_patient(request: Request, payload: PatientCreate):
    return request.app.state.repo.create_patient(payload)


@router.get("/patients/{patient_id}", response_model=PatientRecord)
def get_patient(request: Request, patient_id: str):
    patient = request.app.state.repo.get_patient(patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Paciente no encontrado")
    return patient


@router.get("/patients/{patient_id}/history")
def get_patient_history(request: Request, patient_id: str):
    repo = request.app.state.repo
    patient = repo.get_patient(patient_id)
    if not patient:
        raise HTTPException(status_code=404, detail="Paciente no encontrado")
    sessions = repo.list_sessions(patient_id=patient_id)
    comparisons = repo.list_comparisons(patient_id=patient_id)
    timeline = [
        {
            "session_id": s.id,
            "date": s.recorded_date,
            "exercise_id": s.exercise_id,
            "rom_deg": s.metrics.get("rom_principal_deg"),
            "max_angle_deg": s.metrics.get("angulo_max_clinico_deg"),
            "reps": len(s.metrics.get("repeticiones", [])),
            "stabilized": bool(s.stabilization.get("applied")),
        }
        for s in sorted(sessions, key=lambda item: (item.recorded_date, item.created_at))
        if s.status == "completed"
    ]
    return {
        "patient": patient,
        "sessions": sessions,
        "comparisons": comparisons,
        "timeline": timeline,
    }


@router.get("/exercises", response_model=list[ExerciseDefinition])
def list_exercises(request: Request):
    return request.app.state.repo.list_exercises()


@router.post("/exercises", response_model=ExerciseDefinition, status_code=201)
def create_exercise(request: Request, payload: ExerciseCreate):
    return request.app.state.repo.create_exercise(payload)


@router.patch("/exercises/{exercise_id}", response_model=ExerciseDefinition)
def update_exercise(request: Request, exercise_id: str, patch: ExerciseUpdate):
    updated = request.app.state.repo.update_exercise(exercise_id, patch)
    if not updated:
        raise HTTPException(status_code=404, detail="Ejercicio no encontrado")
    return updated
