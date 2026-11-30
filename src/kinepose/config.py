"""Configuración centralizada de rutas y parámetros de KinePose."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _detect_repo_root() -> Path:
    """Detecta la raíz del repositorio a partir de este archivo."""
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ProtocolConfig:
    """Parámetros del protocolo de captura clínica (RF1 / Hito 2 §2.4.1)."""

    fps_objetivo: float = 30.0
    fps_tolerancia: float = 2.0
    resolucion_min_ancho: int = 1280
    resolucion_min_alto: int = 720
    duracion_min_s: float = 2.0
    desplazamiento_camara_max_p95_pct: float = 0.5
    distancia_camara_m: float = 2.5


@dataclass(frozen=True)
class StabilizationConfig:
    """Parámetros por defecto de la estabilización 2D de video."""

    smoothing_radius: int = 35
    border_crop_pct: float = 0.05
    max_corners: int = 320
    quality_level: float = 0.01
    min_distance: int = 20
    ransac_reproj_threshold: float = 1.8
    exclude_center_pct: float = 0.36
    auto_threshold_p95_pct: float = 0.5
    max_width_process: int = 960


@dataclass(frozen=True)
class Settings:
    """Rutas y parámetros operativos de la aplicación."""

    repo_root: Path
    data_dir: Path
    videos_dir: Path
    sessions_dir: Path
    db_path: Path
    web_dir: Path
    protocol: ProtocolConfig = ProtocolConfig()
    stabilization: StabilizationConfig = StabilizationConfig()
    host: str = "127.0.0.1"
    port: int = 8000

    @classmethod
    def from_env(cls) -> "Settings":
        repo_root = Path(os.environ.get("KINEPOSE_ROOT", _detect_repo_root())).resolve()
        data_dir = Path(os.environ.get("KINEPOSE_DATA_DIR", repo_root / "data")).resolve()
        return cls(
            repo_root=repo_root,
            data_dir=data_dir,
            videos_dir=data_dir / "videos",
            sessions_dir=data_dir / "sessions",
            db_path=data_dir / "kinepose.db",
            web_dir=repo_root / "web",
            host=os.environ.get("KINEPOSE_HOST", "127.0.0.1"),
            port=int(os.environ.get("KINEPOSE_PORT", "8000")),
        )

    def ensure_directories(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.videos_dir.mkdir(parents=True, exist_ok=True)
        self.sessions_dir.mkdir(parents=True, exist_ok=True)


VALID_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov"}
