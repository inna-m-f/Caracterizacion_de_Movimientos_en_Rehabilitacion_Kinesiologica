"""Visualización de resultados: video anotado clínico, gráficos angulares y panel comparativo."""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from kinepose.pipeline.acquisition import abrir_video
from kinepose.pipeline.comparator import (
    ANGULOS_FLEXION,
    NOMBRES,
    a_clinico,
    superponer_esqueletos_2d,
)
from kinepose.pipeline.pose import LADO
from kinepose.pipeline.video_io import transcodificar_h264

FONDO = (13, 22, 26)
TARJETA = (22, 34, 40)
TEAL = (77, 196, 196)
TEXTO = (232, 240, 242)
TENUE = (140, 160, 166)
NARANJA = (245, 158, 11)
VERDE = (74, 222, 128)


def _fuente(tam: int, negrita: bool = False):
    candidatos = [
        "/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"
        if negrita
        else "/usr/share/fonts/opentype/inter/Inter-Regular.otf"
    ]
    try:
        base = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
        candidatos.append(os.path.join(base, "DejaVuSans-Bold.ttf" if negrita else "DejaVuSans.ttf"))
    except Exception:
        pass
    for c in candidatos:
        if os.path.exists(c):
            return ImageFont.truetype(c, tam)
    return ImageFont.load_default()


def _transcodificar_h264(mp4_path: Path) -> None:
    transcodificar_h264(mp4_path)


def guardar_preview_segmentacion(
    frame_rgb: np.ndarray,
    mask: np.ndarray,
    bbox: tuple[int, int, int, int] | None,
    ruta_salida: str | Path,
) -> Path:
    """Genera una imagen lado a lado (cuadro con ROI + silueta binaria PDI) para inspección clínica."""
    out_path = Path(ruta_salida)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frame_rgb.shape[:2]
    target_w = 480
    scale = target_w / max(w, 1)
    th = max(64, int(h * scale))

    left = cv2.resize(frame_rgb, (target_w, th), interpolation=cv2.INTER_AREA)
    mask_r = cv2.resize(mask, (target_w, th), interpolation=cv2.INTER_NEAREST)
    if bbox is not None:
        x, y, bw, bh = bbox
        cv2.rectangle(
            left,
            (int(x * scale), int(y * scale)),
            (int((x + bw) * scale), int((y + bh) * scale)),
            (15, 118, 110),
            2,
        )
    right = np.zeros_like(left)
    right[mask_r > 0] = (77, 196, 196)
    combined = np.hstack([left, right])
    cv2.imwrite(str(out_path), cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
    return out_path


def _arco(img: np.ndarray, vertice, p1, p2, radio: int, color, alpha: float = 0.35) -> tuple[int, int]:
    a1 = np.degrees(np.arctan2(p1[1] - vertice[1], p1[0] - vertice[0]))
    a2 = np.degrees(np.arctan2(p2[1] - vertice[1], p2[0] - vertice[0]))
    d = (a2 - a1 + 540) % 360 - 180
    capa = img.copy()
    c = (int(vertice[0]), int(vertice[1]))
    cv2.ellipse(capa, c, (radio, radio), 0, a1, a1 + d, color, -1, cv2.LINE_AA)
    cv2.addWeighted(capa, alpha, img, 1 - alpha, 0, img)
    cv2.ellipse(img, c, (radio, radio), 0, a1, a1 + d, color, 2, cv2.LINE_AA)
    medio = np.radians(a1 + d / 2)
    return (int(vertice[0] + (radio + 30) * np.cos(medio)), int(vertice[1] + (radio + 30) * np.sin(medio)))


def renderizar_video_anotado(
    ruta_video: str | Path,
    landmarks: np.ndarray,
    series: dict[str, np.ndarray],
    reps: list[dict],
    lado: str,
    principal: str,
    ruta_salida: str | Path,
    fps: float,
    tam: tuple[int, int],
    titulo: str = "",
    ancho_panel: int = 420,
    vis_min: float = 0.5,
    rastro_s: float = 1.5,
) -> Path:
    """Renderiza el video anotado con cadena articular, arcos goniométricos y panel lateral."""
    out_path = Path(ruta_salida)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = tam
    idx = {k: int(v) for k, v in LADO[lado].items()}
    cadena = [idx[k] for k in ("hombro", "cadera", "rodilla", "tobillo", "talon", "pie")] + [idx["tobillo"]]
    nombres = [principal] + [k for k in series if k != principal]
    clin = {k: a_clinico(k, series[k]) for k in nombres}
    t_len = len(landmarks)

    cp = clin[principal]
    valid_cp = cp[~np.isnan(cp)]
    lo = float(np.min(valid_cp) - 5.0) if len(valid_cp) else 0.0
    hi = float(np.max(valid_cp) + 5.0) if len(valid_cp) else 180.0
    if hi - lo < 1.0:
        hi = lo + 10.0

    gx0, gy0, gw, gh = 22, max(220, h - 250), ancho_panel - 44, min(180, max(110, h // 3))

    def to_xy(i: int, v: float) -> tuple[float, float]:
        return (gx0 + i / max(t_len - 1, 1) * gw, gy0 + gh - (v - lo) / (hi - lo) * gh)

    f_tit, f_sub, f_lab = _fuente(26, True), _fuente(16), _fuente(15)
    f_val, f_small = _fuente(34, True), _fuente(13)

    # Pre-render base del panel lateral
    panel_base = Image.new("RGB", (ancho_panel, h), FONDO)
    draw_b = ImageDraw.Draw(panel_base)
    draw_b.text((22, 18), (titulo or "KinePose")[:26], fill=TEXTO, font=f_tit)
    draw_b.text((22, 52), f"Lado {lado} · {len(reps)} repeticiones", fill=TENUE, font=f_sub)
    draw_b.rounded_rectangle([16, gy0 - 26, ancho_panel - 16, gy0 + gh + 26], radius=12, fill=TARJETA)
    draw_b.text((gx0, gy0 - 20), f"{NOMBRES.get(principal, principal)} (°)", fill=TENUE, font=f_small)
    pts_curve = [to_xy(i, float(cp[i])) for i in range(t_len) if not np.isnan(cp[i])]
    if len(pts_curve) >= 2:
        draw_b.line(pts_curve, fill=TEAL, width=3)

    cap = abrir_video(ruta_video)
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), max(fps, 1.0), (w + ancho_panel, h))
    rastro: list[tuple[int, int]] = []
    max_rastro = max(5, int(rastro_s * fps))

    try:
        for i in range(t_len):
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, (w, h))
            lm = landmarks[i]
            vis = lm[:, 3] >= vis_min

            for a_idx, b_idx in zip(cadena[:-1], cadena[1:]):
                if vis[a_idx] and vis[b_idx] and not np.isnan(lm[[a_idx, b_idx], :2]).any():
                    cv2.line(
                        frame,
                        tuple(map(int, lm[a_idx, :2])),
                        tuple(map(int, lm[b_idx, :2])),
                        TEAL[::-1],
                        5,
                        cv2.LINE_AA,
                    )

            if vis[idx["rodilla"]] and not np.isnan(lm[idx["rodilla"], :2]).any():
                rastro.append(tuple(map(int, lm[idx["rodilla"], :2])))
                rastro = rastro[-max_rastro:]
                for j in range(1, len(rastro)):
                    cv2.line(frame, rastro[j - 1], rastro[j], NARANJA[::-1], 3, cv2.LINE_AA)

            if vis[idx["cadera"]] and vis[idx["rodilla"]] and vis[idx["tobillo"]]:
                _arco(frame, lm[idx["rodilla"], :2], lm[idx["cadera"], :2], lm[idx["tobillo"], :2], 32, TEAL[::-1])

            for k_name in ("hombro", "cadera", "rodilla", "tobillo"):
                ji = idx[k_name]
                if vis[ji] and not np.isnan(lm[ji, :2]).any():
                    cv2.circle(frame, tuple(map(int, lm[ji, :2])), 6, TEXTO[::-1], -1, cv2.LINE_AA)

            panel = panel_base.copy()
            dp = ImageDraw.Draw(panel)
            y_cur = 86
            for ang_k in nombres[:3]:
                val = clin[ang_k][i]
                dp.text((22, y_cur), NOMBRES.get(ang_k, ang_k), fill=TENUE, font=f_lab)
                txt = f"{val:.1f}°" if not np.isnan(val) else "--"
                dp.text((22, y_cur + 20), txt, fill=TEXTO if ang_k == principal else VERDE, font=f_val)
                y_cur += 62

            if not np.isnan(cp[i]):
                cx, cy = to_xy(i, float(cp[i]))
                dp.line([(cx, gy0), (cx, gy0 + gh)], fill=NARANJA, width=2)
                dp.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=NARANJA)

            panel_bgr = cv2.cvtColor(np.array(panel), cv2.COLOR_RGB2BGR)
            vw.write(np.hstack([frame, panel_bgr]))
    finally:
        cap.release()
        vw.release()

    _transcodificar_h264(out_path)
    return out_path


def generar_grafico_angulos(
    angulos_crudos: np.ndarray,
    series: dict[str, np.ndarray],
    reps: list[dict],
    fps: float,
    principal: str,
    titulo: str,
    ruta_salida: str | Path,
) -> Path:
    """Genera el gráfico PNG de ángulos crudos vs suavizados con bandas de repeticiones."""
    out_path = Path(ruta_salida)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(len(angulos_crudos)) / max(fps, 1.0)
    fig, ax = plt.subplots(figsize=(11, 4))
    crudo_clin = a_clinico(principal, angulos_crudos)
    ax.plot(t, crudo_clin, ".", ms=2, color="#cbd5e1", label=f"{NOMBRES.get(principal, principal)} crudo")
    colores = ["#0f766e", "#d97706", "#2563eb"]
    for c, (k, v) in zip(colores, series.items()):
        ax.plot(t, a_clinico(k, v), color=c, lw=2, label=f"{NOMBRES.get(k, k)} suavizado")
    for k, rp in enumerate(reps):
        ax.axvspan(rp["inicio"] / fps, rp["fin"] / fps, color="#0f766e", alpha=0.06 if k % 2 else 0.12)
    ax.set_xlabel("Tiempo (s)")
    ax.set_ylabel("Ángulo clínico (°)")
    ax.set_title(titulo)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def generar_panel_comparativo(
    reps_ref: list[dict],
    reps_act: list[dict],
    etq_ref: str,
    etq_act: str,
    angulos: list[str],
    curvas: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    dtw_g: dict[str, float],
    filas: list[dict],
    resumen: str,
    ruta_salida: str | Path,
    titulo: str | None = None,
) -> Path:
    """Genera la figura comparativa PNG (esqueletos + curvas 0-100% + tabla de alertas)."""
    out_path = Path(ruta_salida)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    azul, rojo = "#0f766e", "#dc2626"

    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, max(1, len(angulos)), height_ratios=[0.95, 1.0, 1.05], hspace=0.4, wspace=0.25)
    fig.suptitle(titulo or f"Comparador KinePose: {etq_ref} vs {etq_act}", fontsize=14, weight="bold")

    ax0 = fig.add_subplot(gs[0, :])
    superponer_esqueletos_2d(ax0, reps_ref[0], reps_act[0], colores=(azul, rojo))
    ax0.set_title("Esqueletos superpuestos en 0-25-50-75-100 % del ciclo", fontsize=10)
    ax0.plot([], [], color=azul, lw=3, label=etq_ref)
    ax0.plot([], [], color=rojo, lw=3, label=etq_act)
    ax0.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=9, frameon=False)

    x = np.linspace(0, 100, 101)
    for j, ang in enumerate(angulos):
        cr, sr, ca, sa = curvas[ang]
        ax = fig.add_subplot(gs[1, j])
        ax.plot(x, cr, color=azul, lw=2.2, label=etq_ref)
        ax.plot(x, ca, color=rojo, lw=2.2, label=etq_act)
        if len(reps_ref) > 1:
            ax.fill_between(x, cr - sr, cr + sr, color=azul, alpha=0.12)
        if len(reps_act) > 1:
            ax.fill_between(x, ca - sa, ca + sa, color=rojo, alpha=0.12)
        ax.set_title(f"{NOMBRES.get(ang, ang)} (°)", fontsize=10)
        ax.set_xlabel("% del ciclo")
        ax.grid(alpha=0.25)
        ax.text(0.02, 0.04, f"DTW: {dtw_g[ang]:.1f}°", transform=ax.transAxes, fontsize=8, color="#475569")

    axt = fig.add_subplot(gs[2, :])
    axt.axis("off")
    celdas = [
        [
            f["nombre"],
            f"{f['ref']:.1f} {f['unidad']}",
            f"{f['act']:.1f} {f['unidad']}",
            f"{f['dif']:+.1f} {f['unidad']}",
            f"{f['delta_pct']:+.1f} %",
            "ALERTA" if f["alerta"] else "OK",
        ]
        for f in filas
    ]
    tabla = axt.table(
        cellText=celdas,
        colLabels=["Métrica", etq_ref, etq_act, "Diferencia", "Δ %", "Estado"],
        loc="upper center",
        cellLoc="center",
        colWidths=[0.28, 0.16, 0.16, 0.13, 0.1, 0.1],
    )
    tabla.auto_set_font_size(False)
    tabla.set_fontsize(9)
    tabla.scale(1, 1.35)
    for (r, c), cell in tabla.get_celld().items():
        if r == 0:
            cell.set_facecolor("#0f766e")
            cell.set_text_props(color="white", weight="bold")
        elif filas[r - 1]["alerta"]:
            cell.set_facecolor("#fee2e2")
            if c == 5:
                cell.set_text_props(color=rojo, weight="bold")
    axt.text(
        0.0,
        -0.02,
        resumen,
        transform=axt.transAxes,
        fontsize=9,
        va="top",
        bbox=dict(boxstyle="round", fc="#f8fafc", ec="#cbd5e1"),
    )
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return out_path
