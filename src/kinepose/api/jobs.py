"""Gestor ligero de tareas en segundo plano con seguimiento de progreso por etapa."""
from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Callable

from kinepose.schemas import JobStatus


class JobManager:
    """Ejecuta el pipeline de video fuera del loop HTTP reportando progreso en tiempo real."""

    def __init__(self, max_workers: int = 2) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="kinepose-job")
        self._lock = threading.Lock()
        self._jobs: dict[str, JobStatus] = {}

    def submit(self, session_id: str, fn: Callable[[Callable[[str, int, str], None]], None]) -> JobStatus:
        job_id = f"job-{uuid.uuid4().hex[:10]}"
        status = JobStatus(
            job_id=job_id,
            session_id=session_id,
            status="queued",
            stage="queued",
            progress_pct=0,
            message="En cola para procesamiento...",
        )
        with self._lock:
            self._jobs[job_id] = status

        def _update(stage: str, pct: int, msg: str) -> None:
            with self._lock:
                cur = self._jobs[job_id]
                cur.status = "running" if pct < 100 else "completed"
                cur.stage = stage
                cur.progress_pct = max(0, min(100, int(pct)))
                cur.message = msg
                cur.updated_at = datetime.utcnow().isoformat(timespec="seconds") + "Z"

        def _runner() -> None:
            try:
                _update("starting", 2, "Iniciando análisis de video...")
                fn(_update)
                with self._lock:
                    cur = self._jobs[job_id]
                    cur.status = "completed"
                    cur.stage = "completed"
                    cur.progress_pct = 100
                    cur.message = "Análisis completado."
                    cur.updated_at = datetime.utcnow().isoformat(timespec="seconds") + "Z"
            except Exception as exc:  # noqa: BLE001
                with self._lock:
                    cur = self._jobs[job_id]
                    cur.status = "failed"
                    cur.stage = "failed"
                    cur.error = str(exc)
                    cur.message = f"Error durante el procesamiento: {exc}"
                    cur.updated_at = datetime.utcnow().isoformat(timespec="seconds") + "Z"

        self._executor.submit(_runner)
        return status

    def get(self, job_id: str) -> JobStatus | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy() if job else None

    def list_all(self) -> list[JobStatus]:
        with self._lock:
            return [j.model_copy() for j in self._jobs.values()]
