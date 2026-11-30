"""CLI Etapa 1: Inventaria, clasifica y ordena videos desde Google Drive (solo lectura) o carpeta local.

Uso:
    python scripts/clasificar_videos.py --drive-folder 1fcBCP1dxLuhbU6onlOjaAi_kUtOMdx7q
    python scripts/clasificar_videos.py --local-dir data/raw_videos
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kinepose.catalog.classifier import (  # noqa: E402
    export_catalog_csv,
    export_catalog_json,
    scan_drive_folder,
    scan_local_directory,
    summarize_catalog,
)
from kinepose.config import Settings  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Clasificar y catalogar videos de KinePose.")
    parser.add_argument("--drive-folder", default=None, help="ID de carpeta raíz en Google Drive (solo lectura)")
    parser.add_argument("--local-dir", default=None, help="Carpeta local con videos")
    parser.add_argument("--out-dir", default=None, help="Carpeta donde guardar catalogo_videos.json y .csv")
    args = parser.parse_args()

    settings = Settings.from_env()
    out_dir = Path(args.out_dir) if args.out_dir else settings.data_dir

    if args.drive_folder:
        entries = scan_drive_folder(args.drive_folder)
    elif args.local_dir:
        entries = scan_local_directory(Path(args.local_dir))
    else:
        parser.error("Debes especificar --drive-folder o --local-dir.")

    json_path = out_dir / "catalogo_videos.json"
    csv_path = out_dir / "catalogo_videos.csv"
    export_catalog_json(entries, json_path)
    export_catalog_csv(entries, csv_path)

    print(json.dumps(summarize_catalog(entries), indent=2, ensure_ascii=False))
    print(f"\nCatálogo guardado en:\n  - {json_path}\n  - {csv_path}")


if __name__ == "__main__":
    main()
