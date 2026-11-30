"""Aplicación FastAPI principal de KinePose (API REST + Interfaz Web local)."""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from kinepose import __version__
from kinepose.api.jobs import JobManager
from kinepose.api.routes import comparisons, patients, sessions
from kinepose.config import Settings
from kinepose.storage.repository import KinePoseRepository


def create_app(settings: Settings | None = None) -> FastAPI:
    """Construye y configura la instancia FastAPI lista para ejecución local o pruebas."""
    cfg = settings or Settings.from_env()
    cfg.ensure_directories()

    app = FastAPI(
        title="KinePose API",
        description="Plataforma local de caracterización y comparación de movimientos en rehabilitación kinesiológica.",
        version=__version__,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:8000", "http://localhost:8000", "*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.state.settings = cfg
    app.state.repo = KinePoseRepository(cfg.db_path)
    app.state.jobs = JobManager(max_workers=2)

    app.include_router(patients.router)
    app.include_router(sessions.router)
    app.include_router(comparisons.router)

    @app.get("/api/health")
    def health():
        return {"status": "ok", "version": __version__}

    if cfg.web_dir.exists():
        app.mount("/static", StaticFiles(directory=str(cfg.web_dir)), name="static")

        @app.get("/", include_in_schema=False)
        def serve_index():
            return FileResponse(cfg.web_dir / "index.html")

    return app
