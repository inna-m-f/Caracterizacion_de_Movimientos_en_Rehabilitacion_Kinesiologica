"""Clasificación y ordenamiento de videos por paciente, ejercicio y fecha.

Reglas de diseño:
- Mantiene el primer nombre del paciente (sin apellidos ni datos sensibles).
- Las etiquetas de ejercicio inferidas de nombres de archivo/carpeta se marcan
  explícitamente como tentativas (`verified_by_kinesiologist=False`), ya que no
  fueron asignadas por el kinesiólogo.
- Nunca modifica archivos en Google Drive (solo lectura).
"""
from __future__ import annotations

import csv
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

from kinepose.config import VALID_VIDEO_EXTENSIONS
from kinepose.schemas import CatalogEntry

KNOWN_PATIENTS = ("trinidad", "bryan", "vicente")

EXERCISE_PATTERNS: list[tuple[re.Pattern[str], str, str | None]] = [
    (re.compile(r"mov(?:imiento)?[_\s-]*1(?![0-9])", re.I), "movimiento_1", "Movimiento 1 (tentativo)"),
    (re.compile(r"mov(?:imiento)?[_\s-]*2(?![0-9])|segundo[_\s-]*movimiento", re.I), "movimiento_2", "Movimiento 2 (tentativo)"),
    (re.compile(r"mov(?:imiento)?[_\s-]*3(?![0-9])", re.I), "movimiento_3", "Movimiento 3 (tentativo)"),
    (re.compile(r"mov(?:imiento)?[_\s-]*4(?![0-9])|aro[_\s-]*frontal", re.I), "movimiento_4", "Aro frontal (tentativo)"),
    (re.compile(r"mov(?:imiento)?[_\s-]*5(?![0-9])|balon[_\s-]*lateral", re.I), "movimiento_5", "Balón lateral (tentativo)"),
    (re.compile(r"s?entadilla", re.I), "sentadilla", "Sentadilla (tentativo)"),
]


def _extract_patient(text: str) -> tuple[str, bool]:
    low = text.lower()
    for name in KNOWN_PATIENTS:
        if re.search(rf"(?:^|[^a-z]){name}(?:[^a-z]|$)", low):
            return name.capitalize(), True
    if "chica" in low:
        return "Sin_identificar", False
    return "Sin_identificar", False


def _extract_exercise(text: str) -> tuple[str, str | None]:
    for pattern, ex_id, tentative in EXERCISE_PATTERNS:
        if pattern.search(text):
            return ex_id, tentative
    return "sin_clasificar", None


def _extract_date(text: str) -> str | None:
    # YYYY-MM-DD
    m = re.search(r"(20\d{2})[-_](\d{2})[-_](\d{2})", text)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    # YYYYMMDD
    m = re.search(r"(?<!\d)(20\d{2})(\d{2})(\d{2})(?!\d)", text)
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    # sesionDDMMYYYY (ej. sesion16112026)
    m = re.search(r"sesion(\d{2})(\d{2})(20\d{2})", text, re.I)
    if m:
        return f"{m.group(3)}-{m.group(2)}-{m.group(1)}"
    return None


def _extract_session_tag(filename: str) -> str:
    stem = Path(filename).stem
    tags: list[str] = []
    if m := re.search(r"dia[_\s-]*(\d+)|segundo[_\s-]*dia", stem, re.I):
        tags.append(f"dia{m.group(1)}" if m.group(1) else "dia2")
    if m := re.search(r"serie[_\s-]*(\d+)", stem, re.I):
        tags.append(f"serie{m.group(1)}")
    if m := re.search(r"(?:20\d{6})[_-](\d{6})", stem):
        tags.append(f"h{m.group(1)}")
    if "sirve" in stem.lower():
        tags.append("seleccionado")
    if not tags:
        clean = re.sub(r"[^a-zA-Z0-9]+", "_", stem).strip("_").lower()
        tags.append(clean[:28] or "toma")
    return "_".join(tags)


def classify_video_record(
    filename: str,
    source_path: str,
    source: str = "drive",
    drive_id: str | None = None,
    size_bytes: int | None = None,
) -> CatalogEntry:
    """Clasifica un video a partir de su ruta relativa y nombre de archivo."""
    combined = f"{source_path}/{filename}"
    patient, patient_found = _extract_patient(combined)
    exercise_id, tentative_label = _extract_exercise(combined)
    recorded_date = _extract_date(combined)
    session_tag = _extract_session_tag(filename)
    ext = Path(filename).suffix.lower() or ".mp4"

    date_part = recorded_date or "sin_fecha"
    safe_patient = re.sub(r"[^a-zA-Z0-9_]+", "_", patient)
    target_relpath = f"{safe_patient}/{exercise_id}/{date_part}_{session_tag}{ext}"

    if patient_found and exercise_id != "sin_clasificar" and recorded_date:
        confidence = "alta"
    elif patient_found or exercise_id != "sin_clasificar":
        confidence = "media"
    else:
        confidence = "baja"

    notes_parts: list[str] = []
    if not patient_found:
        notes_parts.append("Paciente pendiente de asignar")
    if exercise_id == "sin_clasificar":
        notes_parts.append("Ejercicio pendiente de clasificar por kinesiólogo")
    else:
        notes_parts.append("Etiqueta de ejercicio tentativa (requiere validación clínica)")
    if not recorded_date:
        notes_parts.append("Fecha no detectada en nombre")

    return CatalogEntry(
        source=source,  # type: ignore[arg-type]
        drive_id=drive_id,
        source_path=source_path,
        filename=filename,
        size_bytes=size_bytes,
        patient_name=patient,
        exercise_id=exercise_id,
        tentative_exercise_label=tentative_label,
        verified_by_kinesiologist=False,
        recorded_date=recorded_date,
        session_tag=session_tag,
        target_relpath=target_relpath,
        classification_confidence=confidence,  # type: ignore[arg-type]
        notes="; ".join(notes_parts),
    )


def mark_probable_duplicates(entries: list[CatalogEntry]) -> list[CatalogEntry]:
    """Marca duplicados probables por tamaño idéntico dentro de la misma fecha/carpeta."""
    seen_by_size: dict[tuple[str | None, int], str] = {}
    for entry in entries:
        if entry.size_bytes and entry.size_bytes > 0:
            key = (entry.recorded_date, entry.size_bytes)
            if key in seen_by_size:
                entry.probable_duplicate_of = seen_by_size[key]
                entry.notes = (entry.notes + "; " if entry.notes else "") + f"Posible duplicado de {seen_by_size[key]}"
            else:
                seen_by_size[key] = f"{entry.source_path}/{entry.filename}"
    return entries


def _gdrive_ls_json(folder_id: str) -> list[dict[str, Any]]:
    proc = subprocess.run(
        ["gdrive", "readonly", "ls", folder_id, "--max", "200", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(proc.stdout)
    return data if isinstance(data, list) else data.get("files", [])


def scan_drive_folder(folder_id: str, prefix: str = "VIDEOS-PDI") -> list[CatalogEntry]:
    """Recorre recursivamente una carpeta de Google Drive en modo solo lectura."""
    entries: list[CatalogEntry] = []

    def _walk(fid: str, rel: str) -> None:
        items = _gdrive_ls_json(fid)
        for item in items:
            name = item.get("name") or item.get("Name") or ""
            item_id = item.get("id") or item.get("ID")
            mime = item.get("mimeType") or item.get("type") or item.get("Type") or ""
            raw_size = item.get("size") or item.get("Size")
            size_bytes = int(raw_size) if str(raw_size).isdigit() else None
            if "folder" in mime.lower():
                _walk(item_id, f"{rel}/{name}")
            elif Path(name).suffix.lower() in VALID_VIDEO_EXTENSIONS:
                entries.append(
                    classify_video_record(
                        filename=name,
                        source_path=rel,
                        source="drive",
                        drive_id=item_id,
                        size_bytes=size_bytes,
                    )
                )

    _walk(folder_id, prefix)
    entries.sort(key=lambda e: (e.patient_name, e.exercise_id, e.recorded_date or "9999", e.filename))
    return mark_probable_duplicates(entries)


def scan_local_directory(root_dir: Path) -> list[CatalogEntry]:
    """Escanea una carpeta local de videos y construye el catálogo clasificado."""
    entries: list[CatalogEntry] = []
    for path in sorted(root_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in VALID_VIDEO_EXTENSIONS:
            rel = str(path.parent.relative_to(root_dir))
            entries.append(
                classify_video_record(
                    filename=path.name,
                    source_path="." if rel == "." else rel,
                    source="local",
                    size_bytes=path.stat().st_size,
                )
            )
    entries.sort(key=lambda e: (e.patient_name, e.exercise_id, e.recorded_date or "9999", e.filename))
    return mark_probable_duplicates(entries)


def summarize_catalog(entries: list[CatalogEntry]) -> dict[str, Any]:
    """Genera resumen estadístico por paciente, ejercicio, fecha y duplicados."""
    by_patient: dict[str, int] = defaultdict(int)
    by_exercise: dict[str, int] = defaultdict(int)
    by_date: dict[str, int] = defaultdict(int)
    duplicates = 0
    for e in entries:
        by_patient[e.patient_name] += 1
        by_exercise[e.exercise_id] += 1
        by_date[e.recorded_date or "sin_fecha"] += 1
        if e.probable_duplicate_of:
            duplicates += 1
    return {
        "total_videos": len(entries),
        "probable_duplicates": duplicates,
        "by_patient": dict(sorted(by_patient.items())),
        "by_exercise": dict(sorted(by_exercise.items())),
        "by_date": dict(sorted(by_date.items())),
    }


def export_catalog_json(entries: list[CatalogEntry], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": summarize_catalog(entries),
        "entries": [e.model_dump() for e in entries],
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def export_catalog_csv(entries: list[CatalogEntry], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "patient_name",
        "exercise_id",
        "tentative_exercise_label",
        "verified_by_kinesiologist",
        "recorded_date",
        "session_tag",
        "filename",
        "source_path",
        "size_bytes",
        "probable_duplicate_of",
        "classification_confidence",
        "target_relpath",
        "drive_id",
        "notes",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for e in entries:
            row = e.model_dump()
            writer.writerow({k: row.get(k) for k in fields})
