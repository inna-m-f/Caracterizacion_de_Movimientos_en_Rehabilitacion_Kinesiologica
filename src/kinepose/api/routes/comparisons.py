"""Rutas API REST para comparaciones inter-sesión, notas clínicas y exportación de informes."""
from __future__ import annotations

import html
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse

from kinepose.pipeline.runner import comparar_sesiones
from kinepose.schemas import ComparisonNoteUpdate, ComparisonRecord, ComparisonRequest

router = APIRouter(prefix="/api", tags=["comparisons"])


def _series_prefix(series_path: str | None) -> Path:
    if not series_path:
        raise HTTPException(status_code=400, detail="La sesión aún no ha sido procesada.")
    p = Path(series_path)
    if not p.exists():
        raise HTTPException(status_code=404, detail="No se encontró el archivo de series de la sesión.")
    return Path(str(p).removesuffix("_series.npz"))


@router.get("/comparisons", response_model=list[ComparisonRecord])
def list_comparisons(request: Request, patient_id: str | None = None):
    return request.app.state.repo.list_comparisons(patient_id=patient_id)


@router.post("/comparisons", response_model=ComparisonRecord, status_code=201)
def create_comparison(request: Request, body: ComparisonRequest):
    repo = request.app.state.repo
    settings = request.app.state.settings

    ref_s = repo.get_session(body.ref_session_id)
    act_s = repo.get_session(body.act_session_id)
    if not ref_s or not act_s:
        raise HTTPException(status_code=404, detail="Sesión de referencia o actual no encontrada")
    if ref_s.status != "completed" or act_s.status != "completed":
        raise HTTPException(status_code=400, detail="Ambas sesiones deben estar procesadas antes de comparar.")

    pref_ref = _series_prefix(ref_s.series_path)
    pref_act = _series_prefix(act_s.series_path)
    out_dir = settings.data_dir / "comparisons"

    result = comparar_sesiones(
        pref_ref,
        pref_act,
        out_dir,
        rep_ref=body.rep_ref,
        rep_act=body.rep_act,
        etq_ref=f"{ref_s.recorded_date} ({ref_s.exercise_id})",
        etq_act=f"{act_s.recorded_date} ({act_s.exercise_id})",
        umbral_pct=body.threshold_pct,
        dif_min_grados=body.min_diff_deg,
    )
    return repo.create_comparison(
        patient_id=act_s.patient_id,
        ref_session_id=ref_s.id,
        act_session_id=act_s.id,
        result=result,
    )


@router.patch("/comparisons/{comparison_id}/notes", response_model=ComparisonRecord)
def save_clinical_notes(request: Request, comparison_id: str, body: ComparisonNoteUpdate):
    updated = request.app.state.repo.update_comparison_notes(comparison_id, body.clinical_notes)
    if not updated:
        raise HTTPException(status_code=404, detail="Comparación no encontrada")
    return updated


@router.get("/comparisons/{comparison_id}/plot")
def get_comparison_plot(request: Request, comparison_id: str):
    comp = request.app.state.repo.get_comparison(comparison_id)
    if not comp or not comp.plot_path or not Path(comp.plot_path).exists():
        raise HTTPException(status_code=404, detail="Gráfico comparativo no disponible")
    return FileResponse(comp.plot_path, media_type="image/png")


@router.get("/comparisons/{comparison_id}/report", response_class=HTMLResponse)
def export_comparison_report(request: Request, comparison_id: str):
    """Genera un informe clínico imprimible en HTML limpio listo para guardar como PDF."""
    repo = request.app.state.repo
    comp = repo.get_comparison(comparison_id)
    if not comp:
        raise HTTPException(status_code=404, detail="Comparación no encontrada")
    patient = repo.get_patient(comp.patient_id)
    patient_name = html.escape(patient.first_name if patient else comp.patient_id)
    diagnosis = html.escape(patient.diagnosis if patient else "")

    rows_html = []
    for m in comp.metrics:
        badge = '<span class="badge alert">Alerta &gt;10%</span>' if m["alerta"] else '<span class="badge ok">Normal</span>'
        rows_html.append(
            f"<tr><td>{html.escape(m['nombre'])}</td>"
            f"<td>{m['ref']:.1f} {m['unidad']}</td>"
            f"<td>{m['act']:.1f} {m['unidad']}</td>"
            f"<td>{m['dif']:+.1f} {m['unidad']}</td>"
            f"<td>{m['delta_pct']:+.1f}%</td>"
            f"<td>{badge}</td></tr>"
        )

    notes_html = html.escape(comp.clinical_notes or "Sin observaciones clínicas registradas.").replace("\n", "<br>")
    doc = f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><title>Informe KinePose · {patient_name}</title>
<style>
  body {{ font-family: Inter, system-ui, sans-serif; color: #0f172a; max-width: 860px; margin: 32px auto; padding: 0 24px; }}
  h1 {{ color: #0f766e; margin-bottom: 4px; }}
  .meta {{ color: #475569; font-size: 14px; margin-bottom: 24px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 20px 0; font-size: 14px; }}
  th, td {{ border-bottom: 1px solid #e2e8f0; padding: 10px 12px; text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  .badge {{ padding: 3px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .badge.ok {{ background: #dcfce7; color: #166534; }}
  .badge.alert {{ background: #fee2e2; color: #991b1b; }}
  .box {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; margin: 16px 0; }}
  .disclaimer {{ font-size: 12px; color: #64748b; margin-top: 28px; border-top: 1px solid #e2e8f0; padding-top: 12px; }}
</style></head><body>
  <h1>KinePose · Informe de Evolución Kinesiológica</h1>
  <div class="meta">Paciente: <strong>{patient_name}</strong> · {diagnosis}<br>
  Comparación: <strong>{html.escape(comp.ref_label)}</strong> vs <strong>{html.escape(comp.act_label)}</strong> · Generado: {html.escape(comp.created_at)}</div>
  <div class="box"><strong>Resumen automático:</strong><br>{html.escape(comp.summary)}</div>
  <table><thead><tr><th>Métrica</th><th>Sesión base</th><th>Sesión actual</th><th>Cambio</th><th>Δ %</th><th>Estado</th></tr></thead>
  <tbody>{''.join(rows_html)}</tbody></table>
  <div class="box"><strong>Observaciones del kinesiólogo:</strong><br>{notes_html}</div>
  <p class="disclaimer">Herramienta de apoyo cuantitativo basada en visión por computador 2D. No reemplaza el diagnóstico ni la evaluación clínica presencial del profesional de kinesiología.</p>
</body></html>"""
    return HTMLResponse(content=doc)
