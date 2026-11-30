"""Repositorio local basado en SQLite para KinePose."""
from __future__ import annotations

import json
import re
import sqlite3
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from kinepose.schemas import (
    ComparisonRecord,
    ExerciseCreate,
    ExerciseDefinition,
    ExerciseUpdate,
    PatientCreate,
    PatientRecord,
    SessionRecord,
)

DEFAULT_EXERCISES: list[ExerciseDefinition] = [
    ExerciseDefinition(
        id="auto",
        name="Detección automática",
        tentative_label="Automático",
        verified_by_kinesiologist=True,
        primary_angle="auto",
        extra_angles=["rodilla", "cadera", "tronco", "hombro", "codo"],
        description="El sistema analiza la cinemática del video y clasifica automáticamente el ejercicio.",
    ),
    ExerciseDefinition(
        id="sentadilla",
        name="Sentadilla / Flexión de rodilla",
        tentative_label="Sentadilla",
        verified_by_kinesiologist=True,
        primary_angle="rodilla",
        extra_angles=["cadera", "tronco"],
        description="Flexión bilateral de rodilla y cadera en postura de pie.",
    ),
    ExerciseDefinition(
        id="flexion_rodilla",
        name="Flexión / extensión de rodilla",
        tentative_label="Flexión de rodilla",
        verified_by_kinesiologist=True,
        primary_angle="rodilla",
        extra_angles=["cadera", "tronco"],
        description="Movilidad articular focalizada en rodilla.",
    ),
    ExerciseDefinition(
        id="flexion_cadera",
        name="Elevación / flexión de cadera",
        tentative_label="Flexión de cadera",
        verified_by_kinesiologist=True,
        primary_angle="cadera",
        extra_angles=["rodilla", "tronco"],
        description="Elevación de miembro inferior o flexión de cadera.",
    ),
    ExerciseDefinition(
        id="elevacion_hombro",
        name="Elevación / abducción de hombro",
        tentative_label="Elevación de hombro",
        verified_by_kinesiologist=True,
        primary_angle="hombro",
        extra_angles=["codo", "tronco"],
        description="Rehabilitación de miembro superior con foco en rango de hombro.",
    ),
    ExerciseDefinition(
        id="flexion_codo",
        name="Flexión / extensión de codo",
        tentative_label="Flexión de codo",
        verified_by_kinesiologist=True,
        primary_angle="codo",
        extra_angles=["hombro", "tronco"],
        description="Movilidad de articulación de codo.",
    ),
    ExerciseDefinition(
        id="inclinacion_tronco",
        name="Control / inclinación de tronco",
        tentative_label="Inclinación de tronco",
        verified_by_kinesiologist=True,
        primary_angle="tronco",
        extra_angles=["cadera", "rodilla"],
        description="Control postural y flexo-extensión de tronco.",
    ),
    ExerciseDefinition(
        id="sin_clasificar",
        name="Sin clasificar (revisar)",
        tentative_label="Sin clasificar",
        verified_by_kinesiologist=False,
        primary_angle="rodilla",
        extra_angles=["cadera", "tronco"],
        description="Movimiento pendiente de clasificación por el kinesiólogo.",
    ),
]

DEFAULT_PATIENTS: list[PatientCreate] = [
    PatientCreate(first_name="Trinidad", diagnosis="Rehabilitación en evaluación"),
    PatientCreate(first_name="Bryan", diagnosis="Rehabilitación en evaluación"),
    PatientCreate(first_name="Vicente", diagnosis="Rehabilitación en evaluación"),
]


def _utc_now() -> str:
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"


class KinePoseRepository:
    """Gestiona la persistencia local en SQLite de pacientes, sesiones y comparaciones."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._seed_defaults()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS patients (
                    id TEXT PRIMARY KEY,
                    first_name TEXT NOT NULL,
                    diagnosis TEXT NOT NULL DEFAULT '',
                    age INTEGER,
                    notes TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS exercises (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    tentative_label TEXT,
                    verified_by_kinesiologist INTEGER NOT NULL DEFAULT 0,
                    primary_angle TEXT NOT NULL DEFAULT 'rodilla',
                    extra_angles_json TEXT NOT NULL DEFAULT '["cadera","tronco"]',
                    default_rotation TEXT,
                    description TEXT NOT NULL DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    patient_id TEXT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
                    exercise_id TEXT NOT NULL REFERENCES exercises(id),
                    recorded_date TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    original_filename TEXT NOT NULL,
                    video_path TEXT NOT NULL,
                    stabilized_video_path TEXT,
                    annotated_video_path TEXT,
                    plot_path TEXT,
                    series_path TEXT,
                    status TEXT NOT NULL DEFAULT 'uploaded',
                    error_message TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    protocol_json TEXT NOT NULL DEFAULT '{}',
                    checklist_json TEXT NOT NULL DEFAULT '{}',
                    camera_motion_json TEXT NOT NULL DEFAULT '{}',
                    stabilization_json TEXT NOT NULL DEFAULT '{}',
                    metrics_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE TABLE IF NOT EXISTS comparisons (
                    id TEXT PRIMARY KEY,
                    patient_id TEXT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
                    ref_session_id TEXT NOT NULL,
                    act_session_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    ref_label TEXT NOT NULL,
                    act_label TEXT NOT NULL,
                    metrics_json TEXT NOT NULL DEFAULT '[]',
                    dtw_json TEXT NOT NULL DEFAULT '{}',
                    curves_json TEXT NOT NULL DEFAULT '{}',
                    skeletons_json TEXT NOT NULL DEFAULT '{}',
                    summary TEXT NOT NULL DEFAULT '',
                    clinical_notes TEXT NOT NULL DEFAULT '',
                    plot_path TEXT
                );
                """
            )

    def _seed_defaults(self) -> None:
        with self._connect() as conn:
            for ex in DEFAULT_EXERCISES:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO exercises (id, name, tentative_label, verified_by_kinesiologist,
                                           primary_angle, extra_angles_json, default_rotation, description)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ex.id,
                        ex.name,
                        ex.tentative_label,
                        1 if ex.verified_by_kinesiologist else 0,
                        ex.primary_angle,
                        json.dumps(ex.extra_angles),
                        ex.default_rotation,
                        ex.description,
                    ),
                )
            p_count = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
            if p_count == 0:
                for idx, pat in enumerate(DEFAULT_PATIENTS, start=1):
                    conn.execute(
                        """
                        INSERT INTO patients (id, first_name, diagnosis, age, notes, created_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (f"pat-{idx:03d}", pat.first_name, pat.diagnosis, pat.age, pat.notes, _utc_now()),
                    )

    # ------------------------------------------------------------------
    # Pacientes
    # ------------------------------------------------------------------
    def list_patients(self, query: str | None = None) -> list[PatientRecord]:
        with self._connect() as conn:
            if query:
                q = f"%{query.strip().lower()}%"
                rows = conn.execute(
                    "SELECT * FROM patients WHERE lower(first_name) LIKE ? OR lower(diagnosis) LIKE ? ORDER BY first_name",
                    (q, q),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM patients ORDER BY first_name").fetchall()
        return [self._enrich_patient(dict(r)) for r in rows]

    def get_patient(self, patient_id: str) -> PatientRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM patients WHERE id = ?", (patient_id,)).fetchone()
        return self._enrich_patient(dict(row)) if row else None

    def create_patient(self, payload: PatientCreate) -> PatientRecord:
        pid = f"pat-{uuid.uuid4().hex[:8]}"
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO patients (id, first_name, diagnosis, age, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (pid, payload.first_name.strip(), payload.diagnosis.strip(), payload.age, payload.notes.strip(), now),
            )
        return self.get_patient(pid)  # type: ignore[return-value]

    def _enrich_patient(self, row: dict[str, Any]) -> PatientRecord:
        sessions = self.list_sessions(patient_id=row["id"])
        completed = [s for s in sessions if s.status == "completed" and s.metrics.get("rom_principal_deg") is not None]
        completed.sort(key=lambda s: (s.recorded_date, s.created_at))
        latest_rom = float(completed[-1].metrics["rom_principal_deg"]) if completed else None
        rom_delta = None
        status = "sin_datos"
        if len(completed) >= 2:
            first_rom = float(completed[0].metrics["rom_principal_deg"])
            rom_delta = round(latest_rom - first_rom, 1)  # type: ignore[operator]
            if rom_delta >= 5.0:
                status = "mejorando"
            elif rom_delta <= -5.0:
                status = "revisar"
            else:
                status = "estable"
        elif len(completed) == 1:
            status = "estable"

        return PatientRecord(
            id=row["id"],
            first_name=row["first_name"],
            diagnosis=row["diagnosis"],
            age=row["age"],
            notes=row["notes"],
            created_at=row["created_at"],
            session_count=len(sessions),
            latest_rom=round(latest_rom, 1) if latest_rom is not None else None,
            rom_delta=rom_delta,
            status=status,  # type: ignore[arg-type]
        )

    # ------------------------------------------------------------------
    # Ejercicios
    # ------------------------------------------------------------------
    def list_exercises(self) -> list[ExerciseDefinition]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM exercises WHERE id != 'auto' ORDER BY name").fetchall()
        return [self._row_to_exercise(dict(r)) for r in rows]

    def get_exercise(self, exercise_id: str) -> ExerciseDefinition | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM exercises WHERE id = ?", (exercise_id,)).fetchone()
        return self._row_to_exercise(dict(row)) if row else None

    def create_exercise(self, payload: ExerciseCreate) -> ExerciseDefinition:
        slug = re.sub(r"[^a-z0-9]+", "_", payload.name.strip().lower()).strip("_")[:36] or "ejercicio"
        ex_id = slug
        if self.get_exercise(ex_id):
            ex_id = f"{slug}_{uuid.uuid4().hex[:4]}"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO exercises (id, name, tentative_label, verified_by_kinesiologist,
                                       primary_angle, extra_angles_json, default_rotation, description)
                VALUES (?, ?, ?, ?, ?, ?, NULL, ?)
                """,
                (
                    ex_id,
                    payload.name.strip(),
                    payload.name.strip(),
                    1 if payload.verified_by_kinesiologist else 0,
                    payload.primary_angle,
                    json.dumps(payload.extra_angles),
                    payload.description.strip(),
                ),
            )
        return self.get_exercise(ex_id)  # type: ignore[return-value]

    def ensure_exercise(
        self,
        exercise_id: str,
        name: str,
        primary_angle: str = "rodilla",
        verified: bool = False,
    ) -> ExerciseDefinition:
        existing = self.get_exercise(exercise_id)
        if existing:
            return existing
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO exercises (id, name, tentative_label, verified_by_kinesiologist,
                                       primary_angle, extra_angles_json, default_rotation, description)
                VALUES (?, ?, ?, ?, ?, ?, NULL, '')
                """,
                (
                    exercise_id,
                    name,
                    name,
                    1 if verified else 0,
                    primary_angle,
                    json.dumps([a for a in ("rodilla", "cadera", "tronco", "hombro", "codo") if a != primary_angle][:2]),
                ),
            )
        return self.get_exercise(exercise_id)  # type: ignore[return-value]

    def update_exercise(self, exercise_id: str, patch: ExerciseUpdate) -> ExerciseDefinition | None:
        current = self.get_exercise(exercise_id)
        if not current:
            return None
        name = patch.name if patch.name is not None else current.name
        primary = patch.primary_angle if patch.primary_angle is not None else current.primary_angle
        extras = patch.extra_angles if patch.extra_angles is not None else current.extra_angles
        verified = (
            patch.verified_by_kinesiologist
            if patch.verified_by_kinesiologist is not None
            else current.verified_by_kinesiologist
        )
        desc = patch.description if patch.description is not None else current.description
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE exercises
                SET name = ?, primary_angle = ?, extra_angles_json = ?,
                    verified_by_kinesiologist = ?, description = ?
                WHERE id = ?
                """,
                (name, primary, json.dumps(extras), 1 if verified else 0, desc, exercise_id),
            )
        return self.get_exercise(exercise_id)

    @staticmethod
    def _row_to_exercise(row: dict[str, Any]) -> ExerciseDefinition:
        return ExerciseDefinition(
            id=row["id"],
            name=row["name"],
            tentative_label=row["tentative_label"],
            verified_by_kinesiologist=bool(row["verified_by_kinesiologist"]),
            primary_angle=row["primary_angle"],
            extra_angles=json.loads(row["extra_angles_json"]),
            default_rotation=row["default_rotation"],
            description=row["description"],
        )

    # ------------------------------------------------------------------
    # Sesiones
    # ------------------------------------------------------------------
    def create_session(
        self,
        *,
        patient_id: str,
        exercise_id: str,
        recorded_date: str,
        original_filename: str,
        video_path: str,
        metadata: dict,
        protocol: dict,
        camera_motion: dict,
        checklist: dict | None = None,
    ) -> SessionRecord:
        sid = f"ses-{uuid.uuid4().hex[:10]}"
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sessions (
                    id, patient_id, exercise_id, recorded_date, created_at,
                    original_filename, video_path, status,
                    metadata_json, protocol_json, checklist_json, camera_motion_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, 'uploaded', ?, ?, ?, ?)
                """,
                (
                    sid,
                    patient_id,
                    exercise_id,
                    recorded_date,
                    now,
                    original_filename,
                    video_path,
                    json.dumps(metadata),
                    json.dumps(protocol),
                    json.dumps(checklist or {}),
                    json.dumps(camera_motion),
                ),
            )
        return self.get_session(sid)  # type: ignore[return-value]

    def update_session_status(
        self,
        session_id: str,
        *,
        status: str,
        exercise_id: str | None = None,
        error_message: str | None = None,
        checklist: dict | None = None,
        stabilized_video_path: str | None = None,
        annotated_video_path: str | None = None,
        plot_path: str | None = None,
        series_path: str | None = None,
        stabilization: dict | None = None,
        metrics: dict | None = None,
    ) -> SessionRecord | None:
        fields = ["status = ?", "error_message = ?"]
        values: list[Any] = [status, error_message]
        if exercise_id is not None:
            fields.append("exercise_id = ?")
            values.append(exercise_id)
        if checklist is not None:
            fields.append("checklist_json = ?")
            values.append(json.dumps(checklist))
        if stabilized_video_path is not None:
            fields.append("stabilized_video_path = ?")
            values.append(stabilized_video_path)
        if annotated_video_path is not None:
            fields.append("annotated_video_path = ?")
            values.append(annotated_video_path)
        if plot_path is not None:
            fields.append("plot_path = ?")
            values.append(plot_path)
        if series_path is not None:
            fields.append("series_path = ?")
            values.append(series_path)
        if stabilization is not None:
            fields.append("stabilization_json = ?")
            values.append(json.dumps(stabilization))
        if metrics is not None:
            fields.append("metrics_json = ?")
            values.append(json.dumps(metrics))
        values.append(session_id)

        with self._connect() as conn:
            conn.execute(f"UPDATE sessions SET {', '.join(fields)} WHERE id = ?", values)
        return self.get_session(session_id)

    def update_session(
        self,
        session_id: str,
        *,
        exercise_id: str | None = None,
        recorded_date: str | None = None,
    ) -> SessionRecord | None:
        fields: list[str] = []
        values: list[Any] = []
        if exercise_id is not None:
            fields.append("exercise_id = ?")
            values.append(exercise_id)
        if recorded_date is not None:
            fields.append("recorded_date = ?")
            values.append(recorded_date)
        if not fields:
            return self.get_session(session_id)
        values.append(session_id)
        with self._connect() as conn:
            conn.execute(f"UPDATE sessions SET {', '.join(fields)} WHERE id = ?", values)
        return self.get_session(session_id)

    def delete_session(self, session_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        return cur.rowcount > 0

    def get_session(self, session_id: str) -> SessionRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        return self._row_to_session(dict(row)) if row else None

    def list_sessions(self, patient_id: str | None = None) -> list[SessionRecord]:
        with self._connect() as conn:
            if patient_id:
                rows = conn.execute(
                    "SELECT * FROM sessions WHERE patient_id = ? ORDER BY recorded_date DESC, created_at DESC",
                    (patient_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM sessions ORDER BY recorded_date DESC, created_at DESC").fetchall()
        return [self._row_to_session(dict(r)) for r in rows]

    @staticmethod
    def _row_to_session(row: dict[str, Any]) -> SessionRecord:
        return SessionRecord(
            id=row["id"],
            patient_id=row["patient_id"],
            exercise_id=row["exercise_id"],
            recorded_date=row["recorded_date"],
            created_at=row["created_at"],
            original_filename=row["original_filename"],
            video_path=row["video_path"],
            stabilized_video_path=row["stabilized_video_path"],
            annotated_video_path=row["annotated_video_path"],
            plot_path=row["plot_path"],
            series_path=row["series_path"],
            status=row["status"],
            error_message=row["error_message"],
            metadata=json.loads(row["metadata_json"]),
            protocol=json.loads(row["protocol_json"]),
            checklist=json.loads(row["checklist_json"]),
            camera_motion=json.loads(row["camera_motion_json"]),
            stabilization=json.loads(row["stabilization_json"]),
            metrics=json.loads(row["metrics_json"]),
        )

    # ------------------------------------------------------------------
    # Comparaciones
    # ------------------------------------------------------------------
    def create_comparison(
        self,
        *,
        patient_id: str,
        ref_session_id: str,
        act_session_id: str,
        result: dict[str, Any],
    ) -> ComparisonRecord:
        cid = f"cmp-{uuid.uuid4().hex[:10]}"
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO comparisons (
                    id, patient_id, ref_session_id, act_session_id, created_at,
                    ref_label, act_label, metrics_json, dtw_json, curves_json,
                    skeletons_json, summary, clinical_notes, plot_path
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '', ?)
                """,
                (
                    cid,
                    patient_id,
                    ref_session_id,
                    act_session_id,
                    now,
                    result["ref_label"],
                    result["act_label"],
                    json.dumps(result["metrics"]),
                    json.dumps(result["dtw_deg"]),
                    json.dumps(result["curves"]),
                    json.dumps(result["skeletons"]),
                    result["summary"],
                    result.get("plot_path"),
                ),
            )
        return self.get_comparison(cid)  # type: ignore[return-value]

    def get_comparison(self, comparison_id: str) -> ComparisonRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM comparisons WHERE id = ?", (comparison_id,)).fetchone()
        return self._row_to_comparison(dict(row)) if row else None

    def list_comparisons(self, patient_id: str | None = None) -> list[ComparisonRecord]:
        with self._connect() as conn:
            if patient_id:
                rows = conn.execute(
                    "SELECT * FROM comparisons WHERE patient_id = ? ORDER BY created_at DESC",
                    (patient_id,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM comparisons ORDER BY created_at DESC").fetchall()
        return [self._row_to_comparison(dict(r)) for r in rows]

    def update_comparison_notes(self, comparison_id: str, clinical_notes: str) -> ComparisonRecord | None:
        with self._connect() as conn:
            conn.execute("UPDATE comparisons SET clinical_notes = ? WHERE id = ?", (clinical_notes, comparison_id))
        return self.get_comparison(comparison_id)

    @staticmethod
    def _row_to_comparison(row: dict[str, Any]) -> ComparisonRecord:
        return ComparisonRecord(
            id=row["id"],
            patient_id=row["patient_id"],
            ref_session_id=row["ref_session_id"],
            act_session_id=row["act_session_id"],
            created_at=row["created_at"],
            ref_label=row["ref_label"],
            act_label=row["act_label"],
            metrics=json.loads(row["metrics_json"]),
            dtw_deg=json.loads(row["dtw_json"]),
            curves=json.loads(row["curves_json"]),
            skeletons=json.loads(row["skeletons_json"]),
            summary=row["summary"],
            clinical_notes=row["clinical_notes"],
            plot_path=row["plot_path"],
        )
