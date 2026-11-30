"""Modelos Pydantic compartidos entre pipeline, repositorio y API REST."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class PatientCreate(BaseModel):
    first_name: str = Field(..., min_length=1, max_length=80, description="Primer nombre del paciente")
    diagnosis: str = Field(default="Evaluación kinesiológica general", max_length=200)
    age: int | None = Field(default=None, ge=1, le=120)
    notes: str = Field(default="", max_length=1000)


class PatientRecord(PatientCreate):
    id: str
    created_at: str
    session_count: int = 0
    latest_rom: float | None = None
    rom_delta: float | None = None
    status: Literal["mejorando", "estable", "revisar", "sin_datos"] = "sin_datos"


class ExerciseDefinition(BaseModel):
    id: str
    name: str
    tentative_label: str | None = None
    verified_by_kinesiologist: bool = False
    primary_angle: str = "rodilla"
    extra_angles: list[str] = Field(default_factory=lambda: ["cadera", "tronco"])
    default_rotation: Literal["cw", "ccw"] | None = None
    description: str = ""


class ExerciseCreate(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    primary_angle: str = Field(default="rodilla")
    extra_angles: list[str] = Field(default_factory=lambda: ["cadera", "tronco"])
    verified_by_kinesiologist: bool = True
    description: str = Field(default="", max_length=500)


class ExerciseUpdate(BaseModel):
    name: str | None = None
    primary_angle: str | None = None
    extra_angles: list[str] | None = None
    verified_by_kinesiologist: bool | None = None
    description: str | None = None


class SessionUpdate(BaseModel):
    exercise_id: str | None = None
    recorded_date: str | None = None


class ProtocolChecklist(BaseModel):
    sagittal_plane: bool = False
    full_body_visible: bool = False
    fixed_distance_25m: bool = False
    clear_background: bool = False
    even_lighting: bool = False


class VideoMetadata(BaseModel):
    ruta: str
    fps: float
    ancho: int
    alto: int
    n_cuadros: int
    duracion_s: float
    orientacion: Literal["vertical", "horizontal"]


class CameraMotionReport(BaseModel):
    desp_medio_pct: float
    desp_p95_pct: float
    camara_fija: bool


class StabilizationReport(BaseModel):
    applied: bool
    mode: Literal["auto", "always", "off"]
    desp_p95_before_pct: float
    desp_p95_after_pct: float
    reduction_pct: float
    elapsed_s: float
    output_video_path: str | None = None


class SessionProcessRequest(BaseModel):
    stabilize_mode: Literal["auto", "always", "off"] = "auto"
    segmentation_preset: Literal["auto", "low_light", "high_contrast"] = "auto"
    primary_angle: str | None = None
    extra_angles: list[str] | None = None
    side: Literal["izq", "der"] | None = None
    rotation: Literal["cw", "ccw"] | None = None
    static_mode: bool = False
    prominence: float = Field(default=10.0, ge=2.0, le=60.0)
    checklist: ProtocolChecklist | None = None


class SessionRecord(BaseModel):
    id: str
    patient_id: str
    exercise_id: str
    recorded_date: str
    created_at: str
    original_filename: str
    video_path: str
    stabilized_video_path: str | None = None
    annotated_video_path: str | None = None
    plot_path: str | None = None
    series_path: str | None = None
    status: Literal["uploaded", "processing", "completed", "failed"] = "uploaded"
    error_message: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    protocol: dict[str, Any] = Field(default_factory=dict)
    checklist: dict[str, Any] = Field(default_factory=dict)
    camera_motion: dict[str, Any] = Field(default_factory=dict)
    stabilization: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)


class JobStatus(BaseModel):
    job_id: str
    session_id: str
    status: Literal["queued", "running", "completed", "failed"]
    stage: str
    progress_pct: int = Field(ge=0, le=100)
    message: str = ""
    error: str | None = None
    updated_at: str = Field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")


class ComparisonRequest(BaseModel):
    ref_session_id: str
    act_session_id: str
    rep_ref: int | None = None
    rep_act: int | None = None
    threshold_pct: float = Field(default=10.0, ge=1.0, le=50.0)
    min_diff_deg: float = Field(default=5.0, ge=1.0, le=30.0)


class ComparisonNoteUpdate(BaseModel):
    clinical_notes: str = Field(..., max_length=4000)


class ComparisonRecord(BaseModel):
    id: str
    patient_id: str
    ref_session_id: str
    act_session_id: str
    created_at: str
    ref_label: str
    act_label: str
    metrics: list[dict[str, Any]]
    dtw_deg: dict[str, float]
    curves: dict[str, Any]
    skeletons: dict[str, Any]
    summary: str
    clinical_notes: str = ""
    plot_path: str | None = None


class CatalogEntry(BaseModel):
    source: Literal["drive", "local"]
    drive_id: str | None = None
    source_path: str
    filename: str
    size_bytes: int | None = None
    patient_name: str
    exercise_id: str
    tentative_exercise_label: str | None = None
    verified_by_kinesiologist: bool = False
    recorded_date: str | None = None
    session_tag: str
    target_relpath: str
    probable_duplicate_of: str | None = None
    classification_confidence: Literal["alta", "media", "baja"]
    notes: str = ""
