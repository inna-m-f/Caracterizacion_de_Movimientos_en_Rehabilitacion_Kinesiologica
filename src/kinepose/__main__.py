"""Punto de entrada CLI: `python -m kinepose` levanta el servidor local."""
from __future__ import annotations

import argparse

import uvicorn

from kinepose.api.app import create_app
from kinepose.config import Settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Inicia la plataforma web local KinePose.")
    parser.add_argument("--host", default=None, help="Host de escucha (por defecto 127.0.0.1)")
    parser.add_argument("--port", type=int, default=None, help="Puerto de escucha (por defecto 8000)")
    args = parser.parse_args()

    settings = Settings.from_env()
    host = args.host or settings.host
    port = args.port or settings.port
    app = create_app(settings)
    print(f"KinePose disponible en http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
