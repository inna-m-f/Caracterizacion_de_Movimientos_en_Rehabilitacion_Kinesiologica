"""Pruebas unitarias para el clasificador y catálogo de videos (Etapa 1)."""
from __future__ import annotations

from kinepose.catalog.classifier import classify_video_record, mark_probable_duplicates


def test_classify_patient_exercise_and_date():
    entry = classify_video_record(
        filename="mov4_aro_frontal_vicente_2026-11-18_serie2.mp4",
        source_path="VIDEOS-PDI/VIDEOS/movimiento4_vicente",
        size_bytes=123456,
    )
    assert entry.patient_name == "Vicente"
    assert entry.exercise_id == "movimiento_4"
    assert entry.recorded_date == "2026-11-18"
    assert entry.verified_by_kinesiologist is False
    assert entry.classification_confidence == "alta"


def test_classify_unidentified_sesion_folder():
    entry = classify_video_record(
        filename="20261116_152709.mp4",
        source_path="VIDEOS-PDI/VIDEOS/sesion16112026",
        size_bytes=59_200_000,
    )
    assert entry.patient_name == "Sin_identificar"
    assert entry.exercise_id == "sin_clasificar"
    assert entry.recorded_date == "2026-11-16"
    assert entry.classification_confidence == "baja"


def test_probable_duplicate_detection():
    e1 = classify_video_record("20261116_152709.mp4", "VIDEOS-PDI/VIDEOS/sesion16112026", size_bytes=59200000)
    e2 = classify_video_record("ejercicio_chica.mp4", "VIDEOS-PDI/VIDEOS/sesion16112026", size_bytes=59200000)
    marked = mark_probable_duplicates([e1, e2])
    assert marked[0].probable_duplicate_of is None
    assert marked[1].probable_duplicate_of is not None
