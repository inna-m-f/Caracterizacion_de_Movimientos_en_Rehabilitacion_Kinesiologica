"""Pruebas de integración de la API REST local de KinePose (Etapa 2 y 4)."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from kinepose.api.app import create_app
from kinepose.config import Settings


def _make_client(tmp_path: Path) -> TestClient:
    repo_root = Path(__file__).resolve().parents[1]
    settings = Settings(
        repo_root=repo_root,
        data_dir=tmp_path / "data",
        videos_dir=tmp_path / "data" / "videos",
        sessions_dir=tmp_path / "data" / "sessions",
        db_path=tmp_path / "data" / "kinepose.db",
        web_dir=repo_root / "web",
    )
    app = create_app(settings)
    return TestClient(app)


def test_health_and_frontend_served(tmp_path: Path):
    client = _make_client(tmp_path)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

    idx = client.get("/")
    assert idx.status_code == 200
    assert "KinePose" in idx.text


def test_patients_and_exercises_crud(tmp_path: Path):
    client = _make_client(tmp_path)
    pats = client.get("/api/patients").json()
    assert len(pats) >= 3  # Trinidad, Bryan, Vicente

    created = client.post("/api/patients", json={"first_name": "Camila", "diagnosis": "Esguince de rodilla", "age": 29})
    assert created.status_code == 201
    pid = created.json()["id"]

    hist = client.get(f"/api/patients/{pid}/history")
    assert hist.status_code == 200
    assert hist.json()["patient"]["first_name"] == "Camila"

    exs = client.get("/api/exercises").json()
    assert any(e["id"] == "elevacion_hombro" for e in exs)
    assert any(e["id"] == "sentadilla" for e in exs)

    new_ex = client.post(
        "/api/exercises",
        json={
            "name": "Abducción de hombro con banda",
            "primary_angle": "hombro",
            "extra_angles": ["codo", "tronco"],
            "description": "Plano frontal",
        },
    )
    assert new_ex.status_code == 201
    ex_id = new_ex.json()["id"]
    assert new_ex.json()["primary_angle"] == "hombro"

    upd = client.patch(
        f"/api/exercises/{ex_id}",
        json={"name": "Abducción de hombro validada", "verified_by_kinesiologist": True},
    )
    assert upd.status_code == 200
    assert upd.json()["verified_by_kinesiologist"] is True


def test_auto_exercise_classifier_lower_and_upper_limb():
    import numpy as np
    from kinepose.pipeline.exercise_classifier import clasificar_ejercicio_automatico

    t = np.linspace(0, 2 * np.pi, 90)
    lm = np.zeros((90, 33, 4), dtype=np.float32)
    lm[:, :, 3] = 0.95
    # Persona de pie (cadera debajo de hombro en Y)
    lm[:, 11, :2] = [100, 100]
    lm[:, 12, :2] = [120, 100]
    lm[:, 23, :2] = [100, 220]

    # Caso 1: Sentadilla (gran ROM en rodilla y cadera)
    ang_squat = {
        "rodilla": 170 - 80 * (0.5 - 0.5 * np.cos(t)),
        "cadera": 170 - 65 * (0.5 - 0.5 * np.cos(t)),
        "tronco": 15 + 10 * (0.5 - 0.5 * np.cos(t)),
        "hombro": np.full(90, 20.0),
        "codo": np.full(90, 170.0),
    }
    res1 = clasificar_ejercicio_automatico(lm, ang_squat, 30.0, "izq")
    assert res1["suggested_exercise_id"] == "sentadilla"
    assert res1["primary_angle"] == "rodilla"

    # Caso 2: Elevación de hombro (tren superior)
    ang_shoulder = {
        "rodilla": np.full(90, 175.0),
        "cadera": np.full(90, 175.0),
        "tronco": np.full(90, 5.0),
        "hombro": 20 + 110 * (0.5 - 0.5 * np.cos(t)),
        "codo": np.full(90, 170.0),
    }
    res2 = clasificar_ejercicio_automatico(lm, ang_shoulder, 30.0, "izq")
    assert res2["suggested_exercise_id"] == "elevacion_hombro"
    assert res2["primary_angle"] == "hombro"


def test_job_manager_completed_only_after_fn_returns():
    import time
    from kinepose.api.jobs import JobManager

    jm = JobManager(max_workers=1)
    saved_to_db = {"done": False}

    def work(emit):
        emit("completed", 100, "Pipeline terminó, guardando en BD...")
        time.sleep(0.15)
        saved_to_db["done"] = True

    job = jm.submit("ses-test", work)
    saw_running_at_99 = False
    for _ in range(50):
        cur = jm.get(job.job_id)
        if cur.status == "running" and cur.progress_pct == 99:
            saw_running_at_99 = True
        if cur.status == "completed":
            assert saved_to_db["done"] is True
            break
        time.sleep(0.02)
    else:
        raise AssertionError("Job no completó a tiempo")
    assert saw_running_at_99 is True
