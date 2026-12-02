"""
M5 - Comparador de sesiones (KinePose, Iteración 3)

Compara dos sesiones YA PROCESADAS del mismo paciente y del mismo ejercicio, leyendo lo que guardó el
pipeline (resultados/<paciente>/sesiones.json + series.npz + calidad.json + registro.json).

    cargar_sesion_guardada(raiz, paciente, sesion_id)   -> dict con series y metadatos
    extraer_repeticiones(sesion)                         -> repeticiones segmentadas y normalizadas 0-100 %
    verificar_comparabilidad(ref, act)                   -> lista de avisos ("bloqueo" | "advertencia")
    comparar_sesiones(raiz, paciente, ref_id, act_id)    -> dict + archivos en resultados/<pac>/comparaciones/

Reutiliza de m4_comparador.py (comparador del Hito 1, que en el documento corresponde a M5):
normalizar_ciclo_movimiento (spline 0-100 %), dtw y evaluar_desviaciones_clinicas (regla Δ% > 10 % y
diferencia >= 5°). Las series nuevas ya están en convención clínica, por eso aquí NO se usa a_clinico.

La regla del 10 % es una regla EXPERIMENTAL del prototipo, no un criterio diagnóstico validado.
"""
from __future__ import annotations

import json
import os

import numpy as np

from kinepose import config_kinepose as CFG
from kinepose import catalogo
from kinepose import m3_pose as m3
from kinepose.m4_comparador import dtw, evaluar_desviaciones_clinicas, normalizar_ciclo_movimiento

N_PUNTOS = 101
CADENAS = {   # cadena dibujada en los esqueletos superpuestos y punto de origen (apoyo)
    "pierna": (("hombro", "cadera", "rodilla", "tobillo", "pie"), "tobillo"),
    "brazo": (("cadera", "hombro", "codo", "muneca"), "hombro"),
}


class ErrorComparacion(Exception):
    pass


# ---------------------------------------------------------------------------
# Carga
# ---------------------------------------------------------------------------
def listar_sesiones(raiz: str, paciente: str) -> list[dict]:
    ruta = os.path.join(raiz, paciente, "sesiones.json")
    if not os.path.exists(ruta):
        return []
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def cargar_sesion_guardada(raiz: str, paciente: str, sesion_id: str) -> dict:
    ent = next((s for s in listar_sesiones(raiz, paciente) if s["sesion_id"] == sesion_id), None)
    if ent is None:
        raise ErrorComparacion(f"La sesión '{sesion_id}' no está registrada para el paciente {paciente}.")
    carpeta = os.path.join(raiz, paciente, ent["carpeta"])
    d = np.load(os.path.join(carpeta, "series.npz"))
    with open(os.path.join(carpeta, "calidad.json"), encoding="utf-8") as f:
        cal = json.load(f)
    with open(os.path.join(carpeta, "registro.json"), encoding="utf-8") as f:
        reg = json.load(f)
    emas = {k[len("ema__"):]: d[k] for k in d.files if k.startswith("ema__")}
    validos = {k[len("valido__"):]: d[k] for k in d.files if k.startswith("valido__")}
    lados = cal["lado_analizado"] if isinstance(cal["lado_analizado"], list) else [cal["lado_analizado"]]
    return {"paciente": paciente, "sesion_id": sesion_id, "fecha": ent["fecha"], "ejercicio": ent["ejercicio"],
            "ej": catalogo.todos(raiz).get(ent["ejercicio"], {}), "carpeta": carpeta, "sha": ent["video_sha256"],
            "t_s": d["t_s"], "fps": float(d["fps"]), "lm": d["landmarks"], "valid": d["valid"], "emas": emas,
            "validos": validos, "principal": cal["angulo_principal"], "lados": lados,
            "nombres": {k: v["nombre"] for k, v in cal["angulos"].items()},
            "validos_pct": {k: v["validos_pct"] for k, v in cal["angulos"].items()},
            "protocolo": cal.get("protocolo", []), "version": reg.get("version_pipeline"),
            "mediapipe": reg.get("mediapipe", {}), "plataforma": reg.get("dependencias", {}).get("plataforma"),
            "etiqueta": f"{ent['fecha']} ({sesion_id[-8:]})"}


def _lado_de(sesion: dict, angulo: str) -> str:
    for l in ("izq", "der"):
        if angulo.endswith("_" + l):
            return l
    return sesion["lados"][0]


# ---------------------------------------------------------------------------
# Repeticiones
# ---------------------------------------------------------------------------
def extraer_repeticiones(sesion: dict) -> dict:
    """Segmenta sobre el ángulo principal (EMA) y normaliza cada repetición a 0-100 % del ciclo.
    Una repetición se USA para comparar si es completa, no atípica y tiene >= 80 % de cuadros válidos."""
    P = CFG.PARAMETROS
    pr = sesion["principal"]
    reps = m3.segmentar_repeticiones(sesion["emas"][pr], sesion["fps"], prom_min=P["rep_prominencia_min"],
                                     prom_rel=P["rep_prominencia_rel"], dist_min_s=P["dist_min_rep_s"],
                                     dur_min_s=P["dur_min_rep_s"], umbral_reposo=P["rep_umbral_reposo"],
                                     hueco_max_s=P["hueco_max_s"])
    for r in reps:
        sl = slice(r["inicio"], r["fin"] + 1)
        r["t_inicio_s"], r["t_fin_s"] = float(sesion["t_s"][r["inicio"]]), float(sesion["t_s"][r["fin"]])
        r["validos_pct"] = float(np.isfinite(sesion["validos"][pr][sl]).mean() * 100)
        r["usada"] = bool(r["completa"] and not r["atipica"] and r["validos_pct"] >= 80)
        r["motivo_exclusion"] = ("" if r["usada"] else "incompleta" if not r["completa"] else
                                 "atípica (duración o rango muy distinto al resto)" if r["atipica"] else
                                 "menos de 80 % de mediciones válidas")
        r["curvas"], r["metricas"] = {}, {"duracion_s": r["duracion_s"]}
        for k, serie in sesion["emas"].items():
            seg = serie[sl]
            ok = np.isfinite(seg).mean() >= 0.8
            r["curvas"][k] = normalizar_ciclo_movimiento(seg, N_PUNTOS) if ok else np.full(N_PUNTOS, np.nan)
            if ok:
                r["metricas"][f"{k}_max"] = float(np.nanmax(seg))
                r["metricas"][f"{k}_rom"] = float(np.nanmax(seg) - np.nanmin(seg))
        r["metricas"][f"{pr}_rom"] = r["rom"]          # el rango del principal se mide desde el reposo
    usadas = [r for r in reps if r["usada"]]
    return {"todas": reps, "usadas": usadas}


def _promedio_metricas(reps: list[dict]) -> dict:
    claves = set.intersection(*[set(r["metricas"]) for r in reps]) if reps else set()
    return {k: float(np.mean([r["metricas"][k] for r in reps])) for k in sorted(claves)}


def _curva_media(reps, k):
    M = np.stack([r["curvas"][k] for r in reps]) if reps else np.full((1, N_PUNTOS), np.nan)
    with np.errstate(all="ignore"):
        return np.nanmean(M, 0), np.nanstd(M, 0)


def _metricas_globales(sesion: dict) -> dict:
    """Respaldo cuando no hay repeticiones confiables: percentiles 5-95 de toda la sesión."""
    m = {}
    for k, v in sesion["emas"].items():
        v = v[np.isfinite(v)]
        if len(v) > 10:
            m[f"{k}_max"] = float(np.percentile(v, 95))
            m[f"{k}_rom"] = float(np.percentile(v, 95) - np.percentile(v, 5))
    return m


# ---------------------------------------------------------------------------
# Comparabilidad
# ---------------------------------------------------------------------------
def verificar_comparabilidad(ref: dict, act: dict, reps_ref=None, reps_act=None) -> list[dict]:
    av = []
    B = lambda m: av.append({"nivel": "bloqueo", "mensaje": m})
    A = lambda m: av.append({"nivel": "advertencia", "mensaje": m})
    if ref["paciente"] != act["paciente"]:
        B("Las sesiones son de pacientes distintos.")
    if ref["sesion_id"] == act["sesion_id"]:
        B("Se eligió la misma sesión dos veces.")
        return av
    if ref["sha"] == act["sha"]:
        B("Ambas sesiones provienen del MISMO archivo de video: la comparación no tiene sentido clínico.")
    if ref["ejercicio"] != act["ejercicio"]:
        B(f"Ejercicios distintos ({ref['ejercicio']} vs {act['ejercicio']}): no se comparan movimientos diferentes.")
        return av
    if ref["fecha"] == act["fecha"]:
        A("Ambas sesiones tienen la misma fecha: probablemente son series de un mismo día, no evolución entre "
          "sesiones.")
    if ref["principal"] != act["principal"]:
        A(f"El ángulo principal difiere ({ref['principal']} vs {act['principal']}); se compara cada ángulo por su nombre.")
    if ref["ej"].get("lateralidad") != "bilateral" and ref["lados"] != act["lados"]:
        A(f"Se analizó un lado distinto en cada sesión ({ref['lados'][0]} vs {act['lados'][0]}): "
          f"probablemente la cámara se ubicó al otro lado. Las diferencias pueden deberse a eso.")
    for s in (ref, act):
        v = s["validos_pct"].get(s["principal"], 0)
        if v < 50:
            B(f"Sesión {s['etiqueta']}: solo {v:.0f} % de mediciones válidas del ángulo principal.")
        elif v < 80:
            A(f"Sesión {s['etiqueta']}: {v:.0f} % de mediciones válidas del ángulo principal.")
        malos = [p["condicion"] for p in s["protocolo"] if p.get("estado") == "no_cumple"
                 and "Frecuencia" not in p["condicion"]]
        if malos:
            A(f"Sesión {s['etiqueta']}: protocolo no cumplido en {', '.join(malos)}.")
    if ref["version"] != act["version"]:
        A(f"Procesadas con versiones distintas del pipeline ({ref['version']} vs {act['version']}).")
    if ref["mediapipe"].get("mediapipe") != act["mediapipe"].get("mediapipe") or \
            ref["mediapipe"].get("backend") != act["mediapipe"].get("backend"):
        A("Procesadas con distinta versión o backend de MediaPipe.")
    if ref["plataforma"] != act["plataforma"]:
        A("Procesadas en equipos/sistemas distintos (MediaPipe no da resultados idénticos entre plataformas; "
          "diferencias de 1-2° pueden deberse a eso).")
    for s, r in ((ref, reps_ref), (act, reps_act)):
        if r is None:
            continue
        if not r["usadas"]:
            A(f"Sesión {s['etiqueta']}: no hay repeticiones confiables; se compara el rango global (p5-p95) "
              f"y no se muestran curvas por ciclo.")
        elif len(r["usadas"]) >= 2:
            roms = np.array([x["rom"] for x in r["usadas"]])
            if np.std(roms) / np.mean(roms) > 0.25:
                A(f"Sesión {s['etiqueta']}: las repeticiones tienen amplitudes muy distintas "
                  f"({roms.min():.0f}°-{roms.max():.0f}°); puede haber variantes del ejercicio mezcladas y el promedio "
                  f"las combina.")
        if len(r["todas"]) > len(r["usadas"]):
            A(f"Sesión {s['etiqueta']}: se excluyeron {len(r['todas']) - len(r['usadas'])} de {len(r['todas'])} "
              f"repeticiones (incompletas, atípicas o con pocos datos).")
    return av


# ---------------------------------------------------------------------------
# Comparación
# ---------------------------------------------------------------------------
def comparar_sesiones(raiz: str, paciente: str, ref_id: str, act_id: str, generar_figura: bool = True) -> dict:
    P = CFG.PARAMETROS
    ref, act = cargar_sesion_guardada(raiz, paciente, ref_id), cargar_sesion_guardada(raiz, paciente, act_id)
    salida = os.path.join(raiz, paciente, "comparaciones", f"{ref_id}__vs__{act_id}")
    os.makedirs(salida, exist_ok=True)
    reps_r = reps_a = None
    if ref["ejercicio"] == act["ejercicio"]:
        reps_r, reps_a = extraer_repeticiones(ref), extraer_repeticiones(act)
    avisos = verificar_comparabilidad(ref, act, reps_r, reps_a)
    out = {"paciente": paciente, "referencia": ref_id, "actual": act_id, "ejercicio": ref["ejercicio"],
           "avisos": avisos, "aviso_clinico": CFG.AVISO_CLINICO,
           "regla_alerta": f"|Δ%| > {P['alerta_umbral_pct']:.0f} % y diferencia >= {P['alerta_dif_min_grados']:.0f}° "
                           f"(regla experimental del prototipo)"}
    if any(a["nivel"] == "bloqueo" for a in avisos):
        out["comparable"] = False
        _guardar(salida, out, ref, act, None, None, None, None)
        return out

    modo = "repeticiones" if reps_r["usadas"] and reps_a["usadas"] else "global"
    if modo == "repeticiones":
        m_ref, m_act = _promedio_metricas(reps_r["usadas"]), _promedio_metricas(reps_a["usadas"])
    else:
        m_ref, m_act = _metricas_globales(ref), _metricas_globales(act)
        m_ref.pop("duracion_s", None); m_act.pop("duracion_s", None)
    filas = evaluar_desviaciones_clinicas(m_ref, m_act, P["alerta_umbral_pct"], P["alerta_dif_min_grados"],
                                          P["alerta_dif_min_s"])
    nombres = {**act["nombres"], **ref["nombres"]}
    # orden de la tabla: ángulo principal primero, luego el orden del ejercicio; la duración al final
    orden = [ref["principal"]] + [k for k in ref["emas"] if k != ref["principal"]]
    clave = lambda f: (len(orden) + 1, 0) if f["metrica"] == "duracion_s" else \
        (orden.index(f["metrica"].rsplit("_", 1)[0]) if f["metrica"].rsplit("_", 1)[0] in orden else len(orden),
         0 if f["metrica"].endswith("_rom") else 1)
    filas.sort(key=clave)
    for f in filas:                                   # nombres propios de KinePose (incluye brazo y lados)
        if f["metrica"] != "duracion_s":
            ang, tipo = f["metrica"].rsplit("_", 1)
            f["nombre"] = f"{nombres.get(ang, ang)} {'máx.' if tipo == 'max' else '(rango)'}"
    curvas, dtw_g = {}, {}
    if modo == "repeticiones":
        for k in ref["emas"]:
            if k in act["emas"]:
                cr, sr = _curva_media(reps_r["usadas"], k)
                ca, sa = _curva_media(reps_a["usadas"], k)
                curvas[k] = (cr, sr, ca, sa)
                if np.isfinite(cr).all() and np.isfinite(ca).all():
                    dtw_g[k], _ = dtw(cr, ca)
    out.update({"comparable": True, "modo": modo, "metricas": filas, "dtw_grados": dtw_g,
                "repeticiones_ref": _resumen_reps(reps_r), "repeticiones_act": _resumen_reps(reps_a),
                "resumen": _resumen_texto(filas, ref, act, dtw_g, nombres, modo, reps_r, reps_a)})
    _guardar(salida, out, ref, act, curvas, reps_r, reps_a, nombres if generar_figura else None)
    out["carpeta"] = salida
    return out


def _resumen_reps(r):
    return [{k: x[k] for k in ("t_inicio_s", "t_fin_s", "duracion_s", "angulo_pico", "rom", "validos_pct", "usada",
                               "motivo_exclusion")} for x in r["todas"]]


def _resumen_texto(filas, ref, act, dtw_g, nombres, modo, reps_r, reps_a):
    L = [f"Comparación de {act['etiqueta']} respecto de {ref['etiqueta']} · "
         f"{ref['ej'].get('nombre', ref['ejercicio'])}."]
    if modo == "repeticiones":
        L.append(f"Repeticiones usadas: {len(reps_r['usadas'])} (referencia) y {len(reps_a['usadas'])} (actual), "
                 f"normalizadas a 0-100 % del ciclo.")
    else:
        L.append("Sin repeticiones confiables en alguna sesión: se compara el rango global (percentiles 5-95).")
    alertas = [f for f in filas if f["alerta"]]
    if not alertas:
        L.append("Ninguna métrica supera la regla experimental (|Δ%| > 10 % y >= 5°).")
    for f in alertas:
        L.append(f"• {f['nombre']} {'aumentó' if f['dif'] > 0 else 'disminuyó'} {abs(f['dif']):.1f}{f['unidad']} "
                 f"({f['delta_pct']:+.0f} %): {f['ref']:.1f} → {f['act']:.1f}{f['unidad']}.")
    if dtw_g:
        L.append("Diferencia media de la forma de la curva (DTW): " +
                 ", ".join(f"{nombres.get(k, k).lower()} {v:.1f}°" for k, v in dtw_g.items()) + ".")
    L.append("Interpretación a cargo del kinesiólogo; no constituye diagnóstico.")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Salidas
# ---------------------------------------------------------------------------
def _limpiar(o):
    if isinstance(o, dict):
        return {k: _limpiar(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_limpiar(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _guardar(salida, out, ref, act, curvas, reps_r, reps_a, nombres):
    with open(os.path.join(salida, "comparacion.json"), "w", encoding="utf-8") as f:
        json.dump(_limpiar(out), f, indent=2, ensure_ascii=False)
    L = [f"KinePose · comparación de sesiones · paciente {out['paciente']}",
         f"Referencia: {ref['etiqueta']} · Actual: {act['etiqueta']} · Ejercicio: {ref['ejercicio']}", ""]
    if not out["comparable"]:
        L.append("NO SE COMPARAN estas sesiones:")
    L += [f"  [{a['nivel']}] {a['mensaje']}" for a in out["avisos"]]
    if out["comparable"]:
        L += ["", out["resumen"], "", "Métrica | referencia | actual | diferencia | Δ% | alerta"]
        L += [f"{f['nombre']} | {f['ref']:.1f} | {f['act']:.1f} | {f['dif']:+.1f} {f['unidad']} | "
              f"{f['delta_pct']:+.1f} % | {'ALERTA' if f['alerta'] else 'ok'}" for f in out["metricas"]]
    L += ["", f"Regla de alerta: {out['regla_alerta']}.", out["aviso_clinico"]]
    with open(os.path.join(salida, "resumen.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    if out["comparable"] and nombres is not None:
        _figura(os.path.join(salida, "comparacion.png"), out, ref, act, curvas, reps_r, reps_a, nombres)
        _figura(os.path.join(salida, "comparacion_curvas.png"), out, ref, act, curvas, reps_r, reps_a, nombres,
                con_tabla=False)


def _esqueleto(sesion, rep, frac, cadena, origen, lado):
    """Puntos de la cadena en la fase `frac` de la repetición, con origen en el punto de apoyo y
    escala = largo de la cadena (permite superponer sesiones grabadas a distinta distancia)."""
    i = int(round(rep["inicio"] + frac * (rep["fin"] - rep["inicio"])))
    idx = [int(m3.LADO[lado][k]) for k in cadena]
    p = sesion["lm"][i, idx, :2].astype(float)
    if not sesion["valid"][i, idx].all():
        return None
    o = sesion["lm"][i, int(m3.LADO[lado][origen]), :2]
    largo = np.sum(np.linalg.norm(np.diff(p, axis=0), axis=1))
    q = (p - o) / max(largo, 1e-6)
    q[:, 1] *= -1
    if lado == "izq" and sesion["ej"].get("vista") == "lateral":
        q[:, 0] *= -1                                # misma orientación visual para ambos lados
    return q


def _figura(ruta, out, ref, act, curvas, reps_r, reps_a, nombres, con_tabla=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    AZ, RO = "#2563eb", "#dc2626"
    angs = list(curvas) if curvas else []
    ncol = max(1, min(4, len(angs)))
    filas_graf = int(np.ceil(len(angs) / ncol)) if angs else 0
    extra = 1 if con_tabla else 0              # con_tabla=False: versión para el informe PDF (la tabla va aparte)
    fig = plt.figure(figsize=(4 * ncol + 2, 3.2 + 2.6 * filas_graf + 3.6 * extra))
    gs = fig.add_gridspec(1 + filas_graf + extra, ncol, height_ratios=[1.0] + [1.0] * filas_graf + [1.3] * extra,
                          hspace=.55)
    fig.suptitle(f"KinePose · {ref['ej'].get('nombre', ref['ejercicio'])} · paciente {out['paciente']}\n"
                 f"referencia {ref['etiqueta']} (azul)  vs  actual {act['etiqueta']} (rojo)", fontsize=12)
    # esqueletos superpuestos en 0-25-50-75-100 % de una repetición representativa
    ax0 = fig.add_subplot(gs[0, :])
    seg = (ref["ej"].get("segmentos") or ["pierna"])[0]
    cadena, origen = CADENAS.get(seg, CADENAS["pierna"])
    if reps_r and reps_r["usadas"] and reps_a["usadas"]:
        rr = sorted(reps_r["usadas"], key=lambda r: r["rom"])[len(reps_r["usadas"]) // 2]
        ra = sorted(reps_a["usadas"], key=lambda r: r["rom"])[len(reps_a["usadas"]) // 2]
        lr, la = _lado_de(ref, ref["principal"]), _lado_de(act, act["principal"])
        for j, fr in enumerate((0, .25, .5, .75, 1)):
            for s, r, l, c in ((ref, rr, lr, AZ), (act, ra, la, RO)):
                q = _esqueleto(s, r, fr, cadena, origen, l)
                if q is not None:
                    ax0.plot(q[:, 0] + j * 1.2, q[:, 1], "-o", color=c, lw=2.5, ms=4, alpha=.85)
            ax0.text(j * 1.2, -1.15 if origen == "tobillo" else -0.75, f"{int(fr * 100)} %", ha="center", color="#555")
        ax0.set_title("Esqueletos superpuestos de una repetición típica (normalizados por largo de la extremidad)",
                      fontsize=9)
    ax0.set_aspect("equal"); ax0.axis("off")
    # curvas medias por ángulo
    x = np.linspace(0, 100, N_PUNTOS)
    for n, k in enumerate(angs):
        ax = fig.add_subplot(gs[1 + n // ncol, n % ncol])
        cr, sr, ca, sa = curvas[k]
        ax.plot(x, cr, color=AZ, lw=2); ax.fill_between(x, cr - sr, cr + sr, color=AZ, alpha=.12)
        ax.plot(x, ca, color=RO, lw=2); ax.fill_between(x, ca - sa, ca + sa, color=RO, alpha=.12)
        ax.set_title(nombres.get(k, k) + (" (principal)" if k == ref["principal"] else ""), fontsize=9)
        ax.set_xlabel("% del ciclo", fontsize=8); ax.set_ylabel("°", fontsize=8); ax.grid(alpha=.3)
        if k in out["dtw_grados"]:
            ax.text(.02, .04, f"DTW {out['dtw_grados'][k]:.1f}°", transform=ax.transAxes, fontsize=8, color="#444")
    if not con_tabla:
        plt.savefig(ruta, dpi=110, bbox_inches="tight")
        plt.close(fig)
        return
    # tabla + resumen + avisos
    axt = fig.add_subplot(gs[-1, :]); axt.axis("off")
    filas = out["metricas"]
    if filas:
        celdas = [[f["nombre"], f"{f['ref']:.1f}", f"{f['act']:.1f}", f"{f['dif']:+.1f} {f['unidad']}",
                   f"{f['delta_pct']:+.1f} %", "ALERTA" if f["alerta"] else "ok"] for f in filas]
        tb = axt.table(cellText=celdas, colLabels=["Métrica", "Referencia", "Actual", "Diferencia", "Δ %", "Regla 10 %"],
                       loc="upper left", cellLoc="center", colWidths=[.3, .1, .1, .12, .1, .1], bbox=[0, .35, .82, .65])
        tb.auto_set_font_size(False); tb.set_fontsize(8)
        for (r, c), cell in tb.get_celld().items():
            if r == 0:
                cell.set_facecolor("#0e6f7c"); cell.set_text_props(color="white", weight="bold")
            elif filas[r - 1]["alerta"]:
                cell.set_facecolor("#fee2e2")
    texto = out["resumen"] + ("\n\nAvisos:\n" + "\n".join(f"- {a['mensaje']}" for a in out["avisos"])
                              if out["avisos"] else "")
    axt.text(0, .3, texto, fontsize=7.5, va="top", wrap=True)
    fig.text(.01, .005, f"{CFG.AVISO_CLINICO} Regla de alerta: {out['regla_alerta']}.", fontsize=6.5, color="#555")
    plt.savefig(ruta, dpi=110, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# [Iteración 4] Datos para el visor animado de la interfaz (lado a lado / superpuesto)
# ---------------------------------------------------------------------------
def datos_visor(raiz: str, paciente: str, ref_id: str, act_id: str, n: int = 60) -> dict:
    """Esqueletos REALES (cadena de la extremidad del ejercicio) de una repetición representativa de cada
    sesión, muestreados en n fases del ciclo 0-100 %, y curvas medias por ángulo para el gráfico."""
    ses = {"ref": cargar_sesion_guardada(raiz, paciente, ref_id), "act": cargar_sesion_guardada(raiz, paciente, act_id)}
    reps = {k: extraer_repeticiones(s) for k, s in ses.items()}
    out = {"curvas": {}, "nombres": {**ses["act"]["nombres"], **ses["ref"]["nombres"]},
           "principal": ses["ref"]["principal"]}
    for k, s in ses.items():
        usadas = reps[k]["usadas"]
        if not usadas:
            out[k] = None
            continue
        r = sorted(usadas, key=lambda x: x["rom"])[len(usadas) // 2]        # repetición de rango mediano
        seg = (s["ej"].get("segmentos") or ["pierna"])[0]
        cadena, origen = CADENAS.get(seg, CADENAS["pierna"])
        lado = _lado_de(s, s["principal"])
        frames = []
        for j in range(n):
            q = _esqueleto(s, r, j / (n - 1), cadena, origen, lado)
            frames.append(None if q is None else np.round(q, 4).tolist())
        out[k] = {"etiqueta": s["etiqueta"], "cadena": list(cadena), "origen": origen, "lado": lado,
                  "frames": frames, "rep": {x: r[x] for x in ("t_inicio_s", "t_fin_s", "rom", "duracion_s")},
                  "n_reps": len(usadas)}
    if out.get("ref") and out.get("act"):
        for a in ses["ref"]["emas"]:
            if a in ses["act"]["emas"]:
                cr, _ = _curva_media(reps["ref"]["usadas"], a)
                ca, _ = _curva_media(reps["act"]["usadas"], a)
                out["curvas"][a] = {"ref": np.round(cr, 2).tolist(), "act": np.round(ca, 2).tolist()}
    return _limpiar(out)


# ---------------------------------------------------------------------------
# Compatibilidad: función del Hito 1 (ya no la usa ningún script; se conserva para no romper código antiguo)
# ---------------------------------------------------------------------------
def comparar_ejecuciones(serie_referencia, serie_actual) -> None:
    """[OBSOLETA] Comparaba los máximos de dos series completas sin segmentar repeticiones."""
    if len(serie_referencia) < 2 or len(serie_actual) < 2:
        print("Error: Se requieren al menos dos cuadros por sesión para comparar.")
        return
    p = np.linspace(0, 100, num=100)
    r = np.interp(p, np.linspace(0, 100, len(serie_referencia)), serie_referencia)
    a = np.interp(p, np.linspace(0, 100, len(serie_actual)), serie_actual)
    d = abs(np.max(a) - np.max(r)) / np.max(r) * 100
    print(f"Pico referencia {np.max(r):.1f}° · pico actual {np.max(a):.1f}° · desviación {d:.1f} %")


# ---------------------------------------------------------------------------
# [Iteración 5] Informe exportable (evento ExportarInforme del Hito 2)
# ---------------------------------------------------------------------------
def exportar_informe_pdf(raiz: str, paciente: str, ref_id: str, act_id: str) -> str:
    """Genera informe.pdf en la carpeta de la comparación con: sesiones comparadas, tabla de métricas con las
    alertas (regla experimental), resumen, avisos de comparabilidad, figura de curvas por ciclo, observaciones
    clínicas guardadas y el aviso de uso. Solo usa matplotlib (ya es dependencia). Devuelve la ruta."""
    import datetime as dt
    import textwrap
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    carpeta = os.path.join(raiz, paciente, "comparaciones", f"{ref_id}__vs__{act_id}")
    ruta_json = os.path.join(carpeta, "comparacion.json")
    comparar_sesiones(raiz, paciente, ref_id, act_id)          # siempre con los datos y la versión actuales
    with open(ruta_json, encoding="utf-8") as f:
        c = json.load(f)
    ses = {s["sesion_id"]: s for s in listar_sesiones(raiz, paciente)}
    obs_ruta = os.path.join(carpeta, "observaciones.txt")
    obs = open(obs_ruta, encoding="utf-8").read().strip() if os.path.exists(obs_ruta) else ""
    ej = catalogo.todos(raiz).get(c.get("ejercicio"), {}).get("nombre", c.get("ejercicio"))
    AZ, RO, GR, TX = "#2b8fb3", "#e4572e", "#5a7177", "#13272c"
    W, H = 8.27, 11.69                                   # A4 vertical, pulgadas

    def bloque(fig, y, texto, size=9.5, color=TX, ancho=105, peso="normal", dy=0.0165):
        for parr in str(texto).split("\n"):
            for lin in (textwrap.wrap(parr, ancho) or [""]):
                fig.text(0.07, y, lin, fontsize=size, color=color, weight=peso, va="top")
                y -= dy * size / 9.5
        return y

    ruta = os.path.join(carpeta, "informe.pdf")
    with PdfPages(ruta) as pdf:
        fig = plt.figure(figsize=(W, H))
        fig.text(0.07, 0.955, "KinePose · Informe de comparación de sesiones", fontsize=16, weight="bold", color=TX)
        fig.text(0.07, 0.932, f"Generado {dt.datetime.now():%Y-%m-%d %H:%M} · pipeline {CFG.VERSION_PIPELINE}",
                 fontsize=9, color=GR)
        y = 0.905
        filas_ses = [("Paciente (ID seudónimo)", paciente), ("Ejercicio", ej)]
        for rol, sid, col in (("Sesión base", c["referencia"], AZ), ("Sesión a comparar", c["actual"], RO)):
            s = ses.get(sid, {})
            filas_ses.append((rol, f"{s.get('fecha', '?')} · {sid}" + (" · enviada por el paciente"
                                                                         if s.get("origen") == "paciente" else "")))
        for k, v in filas_ses:
            fig.text(0.07, y, k, fontsize=9.5, color=GR)
            fig.text(0.33, y, v, fontsize=9.5, color=TX, weight="bold")
            y -= 0.02
        y -= 0.01
        if c.get("avisos"):
            y = bloque(fig, y, "Avisos de comparabilidad", 11, TX, peso="bold") - 0.004
            for a in c["avisos"]:
                y = bloque(fig, y, f"• [{a['nivel']}] {a['mensaje']}", 9, RO if a["nivel"] == "bloqueo" else TX, 110)
            y -= 0.01
        if c.get("comparable"):
            y = bloque(fig, y, "Mediciones (promedio de las repeticiones usadas)", 11, TX, peso="bold") - 0.006
            met = c["metricas"]
            fmt = lambda v, u: f"{v:.1f} s" if u == "s" else f"{v:.0f}°"
            datos = [[m["nombre"], fmt(m["ref"], m["unidad"]), fmt(m["act"], m["unidad"]),
                      ("+" if m["dif"] > 0 else "") + fmt(m["dif"], m["unidad"]), f"{m['delta_pct']:+.0f} %"]
                     for m in met]
            alto = 0.022 * (len(datos) + 1)
            ax = fig.add_axes([0.07, y - alto, 0.86, alto])
            ax.axis("off")
            t = ax.table(cellText=datos, colLabels=["Medida", "Base", "Nueva", "Cambio", "Δ %"], loc="upper left",
                         cellLoc="right", colLoc="right", colWidths=[0.52, 0.12, 0.12, 0.12, 0.12],
                         bbox=[0, 0, 1, 1])
            t.auto_set_font_size(False)
            t.set_fontsize(8.5)
            for (i, j), cel in t.get_celld().items():
                cel.set_edgecolor("#d2dde0")
                if j == 0:
                    cel.set_text_props(ha="left")
                if i == 0:
                    cel.set_text_props(weight="bold", color=GR)
                elif met[i - 1]["alerta"]:
                    cel.set_facecolor("#fde2e2")
                    if j >= 3:
                        cel.set_text_props(color="#b42318", weight="bold")
            y -= alto + 0.012
            y = bloque(fig, y, f"Fondo rojo = alerta: {c['regla_alerta']}.", 8.5, GR, 115) - 0.008
            y = bloque(fig, y, "Resumen", 11, TX, peso="bold") - 0.004
            y = bloque(fig, y, c.get("resumen", ""), 9, TX, 112) - 0.01
        else:
            y = bloque(fig, y, "Estas sesiones no se comparan: ver los avisos de bloqueo.", 10.5, RO, peso="bold")
        y = bloque(fig, y, "Observaciones clínicas", 11, TX, peso="bold") - 0.004
        y = bloque(fig, y, obs or "(sin observaciones guardadas)", 9, TX if obs else GR, 112)
        bloque(fig, 0.06, c.get("aviso_clinico", CFG.AVISO_CLINICO), 8, GR, 125)
        pdf.savefig(fig)
        plt.close(fig)

        png = os.path.join(carpeta, "comparacion_curvas.png")
        if c.get("comparable") and os.path.exists(png):
            im = plt.imread(png)
            fig = plt.figure(figsize=(H, W))                  # página apaisada
            fig.text(0.05, 0.94, "Curvas por ciclo normalizado (0–100 %) y esqueletos representativos", fontsize=13,
                     weight="bold", color=TX)
            asp = im.shape[0] / im.shape[1]
            alto = 0.80
            ancho = min(0.90, alto * W / asp / H)
            ax = fig.add_axes([(1 - ancho) / 2, 0.11, ancho, alto])
            ax.imshow(im)
            ax.axis("off")
            fig.text(0.05, 0.04, "Azul: sesión base · rojo: sesión a comparar. Cada curva es el promedio de las "
                                 "repeticiones válidas (banda: ± 1 desviación estándar),\nnormalizadas por "
                                 "interpolación spline al 0–100 % del ciclo.", fontsize=8.5, color=GR)
            pdf.savefig(fig)
            plt.close(fig)
        d = pdf.infodict()
        d["Title"] = f"KinePose · comparación {paciente}"
        d["Subject"] = "Informe de comparación de sesiones (prototipo académico)"
    return ruta
