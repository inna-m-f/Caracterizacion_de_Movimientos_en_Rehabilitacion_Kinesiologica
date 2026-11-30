"""Pruebas unitarias para la corrección de intercambios L/R y colapsos de pie en M4."""
from __future__ import annotations

import numpy as np

from kinepose.pipeline.pose import calcular_angulos_articulares
from kinepose.pipeline.tracking import (
    corregir_intercambio_piernas,
    medir_jitter_angular,
    suavizar_senales_temporales,
)


def _make_supine_bridge_landmarks(n: int = 90) -> np.ndarray:
    """Genera una secuencia sintética de puente de glúteo a 1 pierna en vista sagital.

    - Cadera/hombro se elevan suavemente (sinusoidal).
    - Rodillas L y R están muy próximas en 2D (~10 px).
    - Pie izquierdo apoyado en colchoneta (y=450), pie derecho elevado (y=300).
    """
    lm = np.zeros((n, 33, 4), dtype=np.float32)
    lm[:, :, 3] = 0.95
    t = np.linspace(0, 2 * np.pi, n)
    lift = 25.0 * (1.0 - np.cos(t))  # 0..50 px elevación de pelvis

    # Hombros fijos en colchoneta
    lm[:, 11, :2] = np.stack([np.full(n, 480.0), np.full(n, 440.0)], axis=1)
    lm[:, 12, :2] = np.stack([np.full(n, 485.0), np.full(n, 438.0)], axis=1)

    # Caderas (L y R ligeramente distintas en Y para verificar que NO se permuten)
    lm[:, 23, :2] = np.stack([np.full(n, 360.0), 430.0 - lift], axis=1)
    lm[:, 24, :2] = np.stack([np.full(n, 365.0), 418.0 - lift], axis=1)

    # Rodillas casi superpuestas en vista sagital (~10 px)
    lm[:, 25, :2] = np.stack([np.full(n, 290.0), 360.0 - 0.5 * lift], axis=1)
    lm[:, 26, :2] = np.stack([np.full(n, 296.0), 352.0 - 0.5 * lift], axis=1)

    # Pie izquierdo apoyado en el suelo (rodilla flexionada ~100°)
    lm[:, 27, :2] = np.stack([np.full(n, 285.0), np.full(n, 455.0)], axis=1)
    lm[:, 29, :2] = np.stack([np.full(n, 292.0), np.full(n, 462.0)], axis=1)
    lm[:, 31, :2] = np.stack([np.full(n, 260.0), np.full(n, 462.0)], axis=1)

    # Pie derecho elevado en el aire (rodilla extendida ~15°)
    lm[:, 28, :2] = np.stack([np.full(n, 220.0), 295.0 - 0.5 * lift], axis=1)
    lm[:, 30, :2] = np.stack([np.full(n, 224.0), 302.0 - 0.5 * lift], axis=1)
    lm[:, 32, :2] = np.stack([np.full(n, 205.0), 282.0 - 0.5 * lift], axis=1)
    return lm


def test_corregir_intercambio_pierna_completa_sin_tocar_caderas():
    clean = _make_supine_bridge_landmarks(90)
    corrupted = clean.copy()

    # Inyectar intercambio completo de pierna (rodilla+tobillo+talón+pie) en cuadros 20..35
    for li, ri in ((25, 26), (27, 28), (29, 30), (31, 32)):
        corrupted[20:36, li] = clean[20:36, ri]
        corrupted[20:36, ri] = clean[20:36, li]

    fixed, stats = corregir_intercambio_piernas(corrupted, fps=30.0)
    assert stats["swaps_pierna"] >= 16
    assert stats["colapsos_filtrados"] == 0

    # Las caderas no deben haberse alterado
    assert np.allclose(fixed[:, 23, :2], clean[:, 23, :2])
    assert np.allclose(fixed[:, 24, :2], clean[:, 24, :2])

    ang_clean = calcular_angulos_articulares(clean, "izq")["rodilla"]
    ang_fixed = calcular_angulos_articulares(fixed, "izq")["rodilla"]
    assert np.nanmax(np.abs(ang_fixed - ang_clean)) < 1e-3


def test_corregir_intercambio_solo_distal_pie():
    clean = _make_supine_bridge_landmarks(80)
    corrupted = clean.copy()

    # Intercambiar SÓLO tobillo/talón/pie manteniendo rodillas fijas
    for li, ri in ((27, 28), (29, 30), (31, 32)):
        corrupted[30:40, li] = clean[30:40, ri]
        corrupted[30:40, ri] = clean[30:40, li]

    fixed, stats = corregir_intercambio_piernas(corrupted, fps=30.0)
    assert (stats["swaps_pierna"] + stats["swaps_pie"]) >= 10

    ang_clean = calcular_angulos_articulares(clean, "izq")["rodilla"]
    ang_fixed = calcular_angulos_articulares(fixed, "izq")["rodilla"]
    assert np.nanmax(np.abs(ang_fixed - ang_clean)) < 5.0


def test_filtrar_colapso_de_tobillos_y_recuperar_pista_original():
    clean = _make_supine_bridge_landmarks(90)
    corrupted = clean.copy()

    # Cuadros 30..34: ambos tobillos/pies colapsan al punto medio (glitch típico en puente de glúteo)
    for li, ri in ((27, 28), (29, 30), (31, 32)):
        mid = 0.5 * (clean[30:35, li, :2] + clean[30:35, ri, :2])
        corrupted[30:35, li, :2] = mid
        corrupted[30:35, ri, :2] = mid

    # Cuadros 35..60: tras el colapso, MediaPipe sale invertido (L<->R)
    for li, ri in ((25, 26), (27, 28), (29, 30), (31, 32)):
        corrupted[35:61, li] = clean[35:61, ri]
        corrupted[35:61, ri] = clean[35:61, li]

    fixed, stats = corregir_intercambio_piernas(corrupted, fps=30.0)
    assert stats["colapsos_filtrados"] >= 5
    assert stats["swaps_pierna"] >= 20

    # Los cuadros colapsados quedan con visibilidad 0 para interpolación limpia
    assert np.all(fixed[30:35, 27, 3] == 0.0)

    ang_raw = calcular_angulos_articulares(corrupted, "izq")["rodilla"]
    ang_fix = calcular_angulos_articulares(fixed, "izq")["rodilla"]
    ang_clean = calcular_angulos_articulares(clean, "izq")["rodilla"]
    sm_fix = suavizar_senales_temporales(ang_fix, fps=30.0)

    assert medir_jitter_angular(ang_fix) < medir_jitter_angular(ang_raw) * 0.25
    assert float(np.nanmax(np.abs(sm_fix - ang_clean))) < 6.0


def test_sin_falsos_positivos_en_sentadilla_bilateral():
    """Con ambos pies juntos en vista sagital (<35 px), no debe enmascarar colapsos."""
    n = 60
    lm = np.zeros((n, 33, 4), dtype=np.float32)
    lm[:, :, 3] = 0.95
    t = np.linspace(0, 2 * np.pi, n)
    squat = 60.0 * (1.0 - np.cos(t))

    lm[:, 23, :2] = np.stack([np.full(n, 300.0), 250.0 + squat], axis=1)
    lm[:, 24, :2] = np.stack([np.full(n, 306.0), 250.0 + squat], axis=1)
    lm[:, 25, :2] = np.stack([340.0 + 0.4 * squat, 350.0 + 0.2 * squat], axis=1)
    lm[:, 26, :2] = np.stack([346.0 + 0.4 * squat, 350.0 + 0.2 * squat], axis=1)
    # Ambos pies juntos en el piso (~12 px de separación)
    lm[:, 27, :2] = np.stack([np.full(n, 300.0), np.full(n, 460.0)], axis=1)
    lm[:, 28, :2] = np.stack([np.full(n, 312.0), np.full(n, 460.0)], axis=1)
    lm[:, 29, :2] = lm[:, 27, :2] + np.array([-8.0, 5.0])
    lm[:, 30, :2] = lm[:, 28, :2] + np.array([-8.0, 5.0])
    lm[:, 31, :2] = lm[:, 27, :2] + np.array([20.0, 5.0])
    lm[:, 32, :2] = lm[:, 28, :2] + np.array([20.0, 5.0])

    fixed, stats = corregir_intercambio_piernas(lm, fps=30.0)
    assert stats["swaps_pierna"] == 0
    assert stats["swaps_pie"] == 0
    assert stats["colapsos_filtrados"] == 0
    assert np.allclose(fixed, lm)
