"""Orquestador unificado del pipeline KinePose (M1 -> Estabilización -> M2 -> M3 -> M4 -> M5)."""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from kinepose.config import StabilizationConfig
from kinepose.pipeline.acquisition import (
    cargar_video,
    estimar_movimiento_camara,
    leer_cuadro,
    verificar_protocolo_captura,
)
from kinepose.pipeline.comparator import (
    a_clinico,
    cargar_sesion,
    curva_promedio,
    dtw,
    evaluar_desviaciones_clinicas,
    extraer_esqueleto_normalizado,
    extraer_repeticion,
    generar_resumen_texto,
    metricas_promedio,
    sesion_como_repeticion_unica,
)
from kinepose.pipeline.exercise_classifier import clasificar_ejercicio_automatico
from kinepose.pipeline.pose import (
    calcular_angulos_articulares,
    estimar_pose_video,
    lado_mas_visible,
    validar_longitud_segmentos,
)
from kinepose.pipeline.segmentation import segmentar_sujeto
from kinepose.pipeline.stabilization import estabilizar_video
from kinepose.pipeline.tracking import (
    corregir_intercambio_piernas,
    detectar_repeticiones,
    medir_jitter_angular,
    suavizar_senales_temporales,
)
from kinepose.pipeline.visualizer import (
    generar_grafico_angulos,
    generar_panel_comparativo,
    guardar_preview_segmentacion,
    renderizar_video_anotado,
)


def analizar_sesion_video(
    video_path: str | Path,
    output_dir: str | Path,
    *,
    primary_angle: str = "auto",
    extra_angles: list[str] | None = None,
    side: str | None = None,
    rotation: str | None = None,
    static_mode: bool = False,
    prominence: float = 10.0,
    stabilize_mode: str = "auto",
    stabilize_cfg: StabilizationConfig | None = None,
    segmentation_preset: str = "auto",
    exercise_label: str | None = None,
    render_video: bool = True,
    progress_cb: Callable[[str, int, str], None] | None = None,
) -> dict:
    """Ejecuta el pipeline completo sobre un video, incluyendo clasificación biomecánica automática."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    in_path = Path(video_path)
    nombre = in_path.stem

    def _emit(stage: str, pct: int, msg: str) -> None:
        if progress_cb:
            progress_cb(stage, pct, msg)

    # 1. M1 — Adquisición y validación de protocolo
    _emit("acquisition", 5, "Validando formato y protocolo de captura...")
    info = cargar_video(in_path)
    protocolo = verificar_protocolo_captura(info)
    camara = estimar_movimiento_camara(in_path)

    # 2. Estabilización 2D (auto / always / off)
    _emit("stabilization", 15, "Evaluando estabilidad de cámara...")
    stab_path = out_dir / f"{nombre}_estabilizado.mp4"
    stab_info = estabilizar_video(
        in_path,
        stab_path,
        cfg=stabilize_cfg,
        mode=stabilize_mode,
        progress_cb=lambda p: _emit("stabilization", 15 + int(p * 0.25), "Estabilizando video..."),
    )
    video_para_pose = Path(stab_info["output_video_path"]) if stab_info["applied"] else in_path

    # 3. M2 — Diagnóstico PDI guiado (sin exponer umbral técnico 0-255 al usuario clínico)
    _emit("segmentation", 42, "Analizando segmentación PDI del sujeto...")
    cuadro_medio = leer_cuadro(video_para_pose, max(0, info["n_cuadros"] // 2))
    use_clahe = segmentation_preset == "low_light"
    k_cierre = 21 if segmentation_preset == "high_contrast" else 15
    mask_pdi, bbox_pdi, seg_metrics = segmentar_sujeto(
        cuadro_medio,
        umbral=None,
        clahe=use_clahe,
        k_cierre=k_cierre,
        devolver_detalle=True,
    )
    seg_metrics["preset"] = segmentation_preset
    seg_preview_path = guardar_preview_segmentacion(
        cuadro_medio,
        mask_pdi,
        bbox_pdi,
        out_dir / f"{nombre}_segmentacion.png",
    )

    # 4. M3 — Estimación de pose articular (MediaPipe)
    _emit("pose", 48, "Estimando puntos articulares (MediaPipe Pose)...")
    r_pose = estimar_pose_video(
        video_para_pose,
        rotacion=rotation,
        modo_estatico=static_mode,
        progress_cb=lambda p: _emit("pose", 48 + int(p * 0.30), "Estimando pose cuadro a cuadro..."),
    )
    lm_raw, fps = r_pose["landmarks"], float(r_pose["fps"])
    lm, swap_stats = corregir_intercambio_piernas(lm_raw, fps=fps)
    lado = side or lado_mas_visible(lm)
    validos = validar_longitud_segmentos(lm, lado)
    lm_val = lm.copy()
    lm_val[~validos, :, 3] = 0.0
    ang = calcular_angulos_articulares(lm_val, lado)

    # 4.5 Clasificación biomecánica automática del ejercicio
    _emit("tracking", 80, "Clasificando patrón de movimiento y suavizando curvas...")
    auto_cls = clasificar_ejercicio_automatico(lm_val, ang, fps, lado)
    resolved_primary = auto_cls["primary_angle"] if primary_angle in ("auto", None, "") else primary_angle
    if resolved_primary not in ang:
        resolved_primary = "rodilla"
    base_extras = extra_angles if extra_angles is not None else ["cadera", "tronco", "hombro", "codo"]
    extras = [a for a in base_extras if a != resolved_primary and a in ang]
    resolved_label = exercise_label or auto_cls["suggested_exercise_name"]

    # 5. M4 — Seguimiento temporal, suavizado y repeticiones
    angulos_objetivo = [resolved_primary] + extras
    series = {k: suavizar_senales_temporales(ang[k], fps) for k in angulos_objetivo if k in ang}
    tipo_pico = "pico" if resolved_primary in ("hombro", "tronco") else "valle"
    reps = detectar_repeticiones(series[resolved_primary], fps, tipo_pico, prominence)
    jitter_crudo = medir_jitter_angular(ang[resolved_primary])
    jitter_suav = medir_jitter_angular(series[resolved_primary])

    clin_principal = a_clinico(resolved_primary, series[resolved_primary])
    valid_clin = clin_principal[~np.isnan(clin_principal)]
    rom_global = float(np.max(valid_clin) - np.min(valid_clin)) if len(valid_clin) else 0.0
    max_clin = float(np.max(valid_clin)) if len(valid_clin) else 0.0

    series_path = out_dir / f"{nombre}_series.npz"
    np.savez_compressed(
        series_path,
        landmarks=lm_val,
        fps=fps,
        crudo=ang[resolved_primary],
        **series,
    )

    # 6. Visualización
    _emit("rendering", 88, "Generando gráficos y video anotado...")
    plot_path = generar_grafico_angulos(
        ang[resolved_primary],
        series,
        reps,
        fps,
        resolved_primary,
        f"{resolved_label} · lado {lado} · {len(reps)} repeticiones",
        out_dir / f"{nombre}_angulos.png",
    )

    annotated_path: Path | None = None
    if render_video:
        annotated_path = renderizar_video_anotado(
            video_para_pose,
            lm_val,
            series,
            reps,
            lado,
            resolved_primary,
            out_dir / f"{nombre}_anotado.mp4",
            fps,
            r_pose["tam"],
            titulo=resolved_label,
        )

    reporte = {
        "video": nombre,
        "info": {k: info[k] for k in ("ancho", "alto", "fps", "duracion_s", "orientacion")},
        "protocolo": protocolo,
        "camara": camara,
        "estabilizacion": stab_info,
        "segmentacion_pdi": seg_metrics,
        "clasificacion_automatica": auto_cls,
        "lado": lado,
        "rotacion": rotation,
        "modo_estatico": static_mode,
        "cuadros_con_pose_pct": round(float(np.mean(~np.isnan(lm[:, 0, 0])) * 100.0), 2),
        "cuadros_descartados_por_anatomia_pct": round(float(np.mean(~validos) * 100.0), 2),
        "correccion_piernas": swap_stats,
        "jitter_crudo_deg": round(jitter_crudo, 3),
        "jitter_suavizado_deg": round(jitter_suav, 3),
        "angulo_principal": resolved_primary,
        "rom_principal_deg": round(rom_global, 2),
        "angulo_max_clinico_deg": round(max_clin, 2),
        "repeticiones": reps,
        "artefactos": {
            "series_npz": str(series_path),
            "grafico_png": str(plot_path),
            "segmentacion_png": str(seg_preview_path),
            "video_anotado_mp4": str(annotated_path) if annotated_path else None,
            "video_estabilizado_mp4": str(stab_path) if stab_info["applied"] else None,
        },
    }
    reporte_path = out_dir / f"{nombre}_reporte.json"
    reporte_path.write_text(json.dumps(reporte, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    _emit("completed", 100, "Análisis completado.")
    return reporte


def comparar_sesiones(
    prefijo_ref: str | Path,
    prefijo_act: str | Path,
    output_dir: str | Path,
    *,
    rep_ref: int | None = None,
    rep_act: int | None = None,
    etq_ref: str | None = None,
    etq_act: str | None = None,
    umbral_pct: float = 10.0,
    dif_min_grados: float = 5.0,
) -> dict:
    """Compara dos sesiones procesadas y devuelve métricas, curvas 0-100%, esqueletos animados y gráfico."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _prep(pref: str | Path, k: int | None, etq: str | None):
        ses = cargar_sesion(pref, etq)
        completas = [i + 1 for i, r in enumerate(ses["reps"]) if r["completa"]]
        if k:
            reps = [extraer_repeticion(ses, k)]
            label = reps[0]["etiqueta"]
        elif completas:
            reps = [extraer_repeticion(ses, i) for i in completas]
            label = f"{ses['etiqueta']} (prom. {len(reps)} rep.)"
        elif ses["reps"]:
            reps = [extraer_repeticion(ses, i + 1) for i in range(len(ses["reps"]))]
            label = f"{ses['etiqueta']} (prom. {len(reps)} rep.)"
        else:
            reps = [sesion_como_repeticion_unica(ses)]
            label = reps[0]["etiqueta"]
        return ses, reps, label

    ses_r, reps_r, label_r = _prep(prefijo_ref, rep_ref, etq_ref)
    ses_a, reps_a, label_a = _prep(prefijo_act, rep_act, etq_act)

    comunes = [a for a in ses_r["series"] if a in ses_a["series"]]
    principal = ses_r["principal"] if ses_r["principal"] in comunes else comunes[0]
    angulos = [principal] + [a for a in comunes if a != principal]

    m_ref = metricas_promedio(reps_r, angulos)
    m_act = metricas_promedio(reps_a, angulos)
    filas = evaluar_desviaciones_clinicas(m_ref, m_act, umbral_pct, dif_min_grados)

    curvas_np: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    curvas_json: dict[str, dict] = {}
    dtw_g: dict[str, float] = {}
    for ang in angulos:
        cr, sr = curva_promedio(reps_r, ang)
        ca, sa = curva_promedio(reps_a, ang)
        cr_c, ca_c = a_clinico(ang, cr), a_clinico(ang, ca)
        curvas_np[ang] = (cr_c, sr, ca_c, sa)
        dtw_val, _ = dtw(cr_c, ca_c)
        dtw_g[ang] = round(dtw_val, 2)
        curvas_json[ang] = {
            "pct": list(range(101)),
            "ref": [None if np.isnan(v) else round(float(v), 2) for v in cr_c],
            "act": [None if np.isnan(v) else round(float(v), 2) for v in ca_c],
            "dtw_deg": dtw_g[ang],
        }

    resumen = generar_resumen_texto(filas, label_r, label_a, dtw_g)
    nombre_plot = f"comparacion_{Path(prefijo_ref).name}_vs_{Path(prefijo_act).name}.png"
    plot_path = generar_panel_comparativo(
        reps_r,
        reps_a,
        label_r,
        label_a,
        angulos,
        curvas_np,
        dtw_g,
        filas,
        resumen,
        out_dir / nombre_plot,
    )

    pcts_anim = tuple(range(0, 101, 5))
    esqueletos = {
        "ref": extraer_esqueleto_normalizado(reps_r[0], porcentajes=pcts_anim),
        "act": extraer_esqueleto_normalizado(reps_a[0], porcentajes=pcts_anim),
    }
    return {
        "ref_label": label_r,
        "act_label": label_a,
        "metrics": filas,
        "dtw_deg": dtw_g,
        "curves": curvas_json,
        "skeletons": esqueletos,
        "summary": resumen,
        "plot_path": str(plot_path),
    }
