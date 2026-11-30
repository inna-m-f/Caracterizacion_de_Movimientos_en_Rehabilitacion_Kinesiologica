"""Punto de entrada principal de KinePose.

Inicia la plataforma web local (API FastAPI + interfaz clínica) en http://127.0.0.1:8000.
Equivalente a ejecutar `python -m kinepose`.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from kinepose.__main__ import main  # noqa: E402

if __name__ == "__main__":
    main()
