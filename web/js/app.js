import { api } from "./api.js";

const state = {
  role: "clinician", // "clinician" | "patient"
  view: "patients",
  patients: [],
  exercises: [],
  selectedPatientId: null,
  statusFilter: "all",
  selectedFile: null,
  portalFile: null,
  currentComparison: null,
  skelMode: "overlay", // "overlay" | "side" | "videos"
  showGuides: true,
  cyclePct: 50,
  playTimer: null,
  comparatorSessions: [],
  activeJobRunning: false,
};

const ANGLE_NAMES = {
  rodilla: "Flexión de rodilla",
  cadera: "Flexión de cadera",
  hombro: "Elevación de hombro",
  codo: "Flexión de codo",
  tronco: "Inclinación del tronco",
  muslo: "Inclinación del muslo",
  pierna: "Inclinación de la pierna",
};

const VIEW_LABELS = {
  patients: "Pacientes",
  "new-session": "Nueva sesión",
  comparator: "Comparador inter-sesión",
  exercises: "Catálogo de ejercicios",
  "patient-portal": "Portal Paciente",
};

const STATUS_META = {
  mejorando: { cls: "badge-success", label: "Mejorando" },
  estable: { cls: "badge-neutral", label: "Estable" },
  revisar: { cls: "badge-danger", label: "Revisar" },
  sin_datos: { cls: "badge-neutral", label: "Sin sesiones" },
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => [...document.querySelectorAll(sel)];

function esc(str) {
  return String(str ?? "").replace(/[&<>"']/g, (m) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  }[m]));
}

function toast(msg, isError = false) {
  const el = document.createElement("div");
  el.className = `toast${isError ? " error" : ""}`;
  el.textContent = msg;
  $("#toast-container").appendChild(el);
  setTimeout(() => el.remove(), 3800);
}

function getSelectedPatient() {
  return state.patients.find((p) => p.id === state.selectedPatientId) || null;
}

function exerciseLabel(exId) {
  const ex = state.exercises.find((e) => e.id === exId);
  return ex ? ex.name : exId;
}

function updateBreadcrumb() {
  const pat = getSelectedPatient();
  const label = VIEW_LABELS[state.view] || state.view;
  const tail = pat && state.view !== "exercises" ? `<span>/</span><span>${esc(pat.first_name)}</span>` : "";
  $("#topbar-breadcrumb").innerHTML = `<span>KinePose</span><span>/</span><strong>${esc(label)}</strong>${tail}`;
}

function setRole(role) {
  state.role = role;
  $("#app-shell").classList.toggle("portal-mode", role === "patient");
  $$(".role-btn").forEach((b) => {
    const active = b.dataset.role === role;
    b.classList.toggle("active", active);
    b.setAttribute("aria-selected", String(active));
  });
  if (role === "patient") {
    switchView("patient-portal");
  } else {
    switchView(state.view === "patient-portal" ? "patients" : state.view);
  }
}

function switchView(viewId) {
  stopPlayback();
  state.view = viewId;
  $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${viewId}`));
  $$(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.view === viewId));
  updateBreadcrumb();

  if (viewId === "new-session" && !state.activeJobRunning) resetNewSessionForm();
  if (viewId === "comparator") refreshComparatorSelectors();
  if (viewId === "patient-portal") refreshPortal();
  if (viewId === "exercises") renderExercises();
}

// ---------------------------------------------------------------------------
// Sincronización de datos y paciente activo global
// ---------------------------------------------------------------------------
async function refreshData() {
  const [patients, exercises] = await Promise.all([api.listPatients(), api.listExercises()]);
  state.patients = patients;
  state.exercises = exercises;

  if (!state.selectedPatientId && patients.length > 0) {
    state.selectedPatientId = patients[0].id;
  }

  populateSelects();
  renderPatientsList();
  updateBreadcrumb();

  if (state.selectedPatientId) {
    await renderPatientDetail(state.selectedPatientId);
  }
  if (state.view === "comparator") await refreshComparatorSelectors();
  if (state.view === "patient-portal") await refreshPortal();
  if (state.view === "exercises") renderExercises();
}

function populateSelects() {
  const patOpts = state.patients.map((p) => `<option value="${p.id}">${esc(p.first_name)}</option>`).join("");
  ["#global-patient-select", "#ns-patient", "#cmp-patient"].forEach((sel) => {
    const el = $(sel);
    el.innerHTML = patOpts;
    if (state.selectedPatientId) el.value = state.selectedPatientId;
  });

  const exOpts = state.exercises
    .map((e) => {
      const needsTag = !e.verified_by_kinesiologist && !/tentativo|pendiente/i.test(e.name);
      return `<option value="${e.id}">${esc(e.name)}${needsTag ? " (tentativo)" : ""}</option>`;
    })
    .join("");
  const autoOpt = `<option value="auto" selected>Detección automática (recomendado)</option>`;
  $("#ns-exercise").innerHTML = autoOpt + exOpts;
  $("#portal-exercise").innerHTML = autoOpt + exOpts;
}

async function setGlobalPatient(patientId) {
  state.selectedPatientId = patientId;
  ["#global-patient-select", "#ns-patient", "#cmp-patient"].forEach((sel) => {
    const el = $(sel);
    if (el) el.value = patientId;
  });
  updateBreadcrumb();
  renderPatientsList();
  await renderPatientDetail(patientId);
  if (state.view === "comparator") await refreshComparatorSelectors();
  if (state.view === "patient-portal") await refreshPortal();
}

// ---------------------------------------------------------------------------
// Vista 1: Pacientes e historial
// ---------------------------------------------------------------------------
function renderPatientsList() {
  const q = ($("#patient-search").value || "").trim().toLowerCase();
  const filtered = state.patients.filter((p) => {
    const matchText = !q || p.first_name.toLowerCase().includes(q) || p.diagnosis.toLowerCase().includes(q);
    const matchStatus = state.statusFilter === "all" || p.status === state.statusFilter;
    return matchText && matchStatus;
  });

  const container = $("#patients-list");
  if (!filtered.length) {
    container.innerHTML = `<div class="empty-state"><h3>Sin resultados</h3><p>No hay pacientes que coincidan con el filtro aplicado.</p></div>`;
    return;
  }

  container.innerHTML = filtered
    .map((p) => {
      const m = STATUS_META[p.status] || STATUS_META.sin_datos;
      const rom = p.latest_rom != null ? `ROM ${p.latest_rom}°` : "Sin mediciones";
      return `
        <div class="patient-item ${p.id === state.selectedPatientId ? "selected" : ""}" data-patient-id="${p.id}">
          <div>
            <div class="patient-item-name">${esc(p.first_name)}</div>
            <div class="patient-item-meta">${esc(p.diagnosis)} · ${p.session_count} sesión(es) · <span class="num">${rom}</span></div>
          </div>
          <span class="badge ${m.cls}">${m.label}</span>
        </div>`;
    })
    .join("");

  container.querySelectorAll(".patient-item").forEach((row) => {
    row.addEventListener("click", () => setGlobalPatient(row.dataset.patientId));
  });
}

async function renderPatientDetail(patientId) {
  const history = await api.getPatientHistory(patientId);
  const p = history.patient;
  const sessions = history.sessions;
  const timeline = history.timeline;
  const completedCount = sessions.filter((s) => s.status === "completed").length;
  const deltaTxt = p.rom_delta != null ? `${p.rom_delta >= 0 ? "+" : ""}${p.rom_delta}°` : "--";

  const rowsHtml = sessions.length
    ? `
      <div class="table-wrap">
        <table class="data-table">
          <thead>
            <tr>
              <th>Fecha</th>
              <th>Ejercicio</th>
              <th>ROM</th>
              <th>Reps</th>
              <th>Estabilización</th>
              <th>Estado</th>
              <th></th>
            </tr>
          </thead>
          <tbody>
            ${sessions
              .map((s) => {
                const rom = s.metrics?.rom_principal_deg != null ? `${s.metrics.rom_principal_deg}°` : "--";
                const reps = (s.metrics?.repeticiones || []).length;
                const stab = s.stabilization?.applied
                  ? `<span class="badge badge-success">Aplicada (-${s.stabilization.reduction_pct}%)</span>`
                  : `<span class="badge badge-neutral">No requerida</span>`;
                const st =
                  s.status === "completed"
                    ? `<span class="badge badge-success">Completada</span>`
                    : s.status === "failed"
                    ? `<span class="badge badge-danger">Error</span>`
                    : `<span class="badge badge-warning">${esc(s.status)}</span>`;
                return `
                  <tr>
                    <td class="mono">${esc(s.recorded_date)}</td>
                    <td>${esc(exerciseLabel(s.exercise_id))}</td>
                    <td class="mono">${rom}</td>
                    <td class="mono">${reps}</td>
                    <td>${stab}</td>
                    <td>${st}</td>
                    <td style="text-align:right;">
                      ${s.status === "completed" ? `<button class="btn btn-secondary btn-sm btn-view-session" data-sid="${s.id}">Ver detalle</button>` : ""}
                    </td>
                  </tr>`;
              })
              .join("")}
          </tbody>
        </table>
      </div>`
    : `<div class="empty-state"><h3>Sin sesiones registradas</h3><p>Registra la primera grabación de ${esc(p.first_name)} para comenzar el seguimiento.</p></div>`;

  $("#patient-detail-card").innerHTML = `
    <div class="card-header">
      <div>
        <h2 class="card-title" style="font-size:18px;">${esc(p.first_name)}</h2>
        <p class="card-subtitle">${esc(p.diagnosis)}${p.age ? ` · ${p.age} años` : ""}</p>
      </div>
      <div class="action-row">
        <button class="btn btn-secondary btn-sm" id="btn-detail-new">Registrar sesión</button>
        <button class="btn btn-primary btn-sm" id="btn-detail-cmp" ${completedCount < 2 ? "disabled" : ""}>Comparar sesiones</button>
      </div>
    </div>

    <div class="kpi-strip">
      <div class="kpi-box"><div class="kpi-label">Sesiones totales</div><div class="kpi-value num">${p.session_count}</div><div class="kpi-sub">${completedCount} analizada(s)</div></div>
      <div class="kpi-box"><div class="kpi-label">Último ROM</div><div class="kpi-value num">${p.latest_rom != null ? p.latest_rom + "°" : "--"}</div><div class="kpi-sub">Articulación principal</div></div>
      <div class="kpi-box"><div class="kpi-label">Evolución acumulada</div><div class="kpi-value num">${deltaTxt}</div><div class="kpi-sub">Primera vs. última</div></div>
      <div class="kpi-box"><div class="kpi-label">Estado clínico</div><div class="kpi-value" style="font-size:15px;margin-top:7px;"><span class="badge ${(STATUS_META[p.status] || STATUS_META.sin_datos).cls}">${(STATUS_META[p.status] || STATUS_META.sin_datos).label}</span></div></div>
    </div>

    ${renderRomEvolutionSvg(timeline)}

    <div style="margin-top:20px;">
      <div class="card-header" style="margin-bottom:10px;">
        <h3 class="card-title">Historial de sesiones</h3>
      </div>
      ${rowsHtml}
    </div>
  `;

  $("#btn-detail-new").addEventListener("click", () => switchView("new-session"));
  $("#btn-detail-cmp").addEventListener("click", () => switchView("comparator"));
  $$(".btn-view-session").forEach((b) => b.addEventListener("click", () => openSessionDetailModal(b.dataset.sid)));
}

function renderRomEvolutionSvg(timeline) {
  if (timeline.length < 2) {
    return `<div class="svg-light-stage"><p class="card-subtitle" style="text-align:center;margin:8px 0;">Se requieren al menos 2 sesiones analizadas para graficar la curva de evolución del ROM.</p></div>`;
  }
  const w = 640, h = 150, padL = 42, padR = 24, padT = 18, padB = 28;
  const vals = timeline.map((t) => Number(t.rom_deg ?? 0));
  const minV = Math.max(0, Math.floor((Math.min(...vals) - 10) / 10) * 10);
  const maxV = Math.ceil((Math.max(...vals) + 10) / 10) * 10;
  const span = Math.max(20, maxV - minV);

  const pts = timeline.map((t, i) => {
    const x = padL + (i / (timeline.length - 1)) * (w - padL - padR);
    const y = h - padB - ((vals[i] - minV) / span) * (h - padT - padB);
    return { x, y, val: vals[i], date: t.date };
  });

  const grid = [0, 0.5, 1]
    .map((f) => {
      const y = h - padB - f * (h - padT - padB);
      const v = Math.round(minV + f * span);
      return `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3 3"/><text x="6" y="${y + 4}" font-size="11" fill="#64748b">${v}°</text>`;
    })
    .join("");

  const poly = pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
  const dots = pts
    .map(
      (p) => `
      <circle cx="${p.x}" cy="${p.y}" r="4.5" fill="#0f766e" stroke="#fff" stroke-width="1.8"><title>${p.date}: ${p.val}°</title></circle>
      <text x="${p.x}" y="${p.y - 9}" text-anchor="middle" font-size="11" font-weight="600" fill="#0f172a">${p.val.toFixed(0)}°</text>
      <text x="${p.x}" y="${h - 8}" text-anchor="middle" font-size="10.5" fill="#64748b">${p.date.slice(5)}</text>`
    )
    .join("");

  return `
    <div class="svg-light-stage">
      <div class="card-subtitle" style="margin-bottom:6px;">Evolución del rango de movimiento (ROM)</div>
      <svg viewBox="0 0 ${w} ${h}" width="100%" height="150">
        ${grid}
        <polyline fill="none" stroke="#0f766e" stroke-width="2.5" points="${poly}" />
        ${dots}
      </svg>
    </div>`;
}

// ---------------------------------------------------------------------------
// Modal: Detalle Completo de Sesión
// ---------------------------------------------------------------------------
async function openSessionDetailModal(sessionId) {
  const s = await api.getSession(sessionId);
  const m = s.metrics || {};
  const seg = m.segmentacion_pdi || {};
  const reps = m.repeticiones || [];

  $("#modal-session-title").textContent = `${exerciseLabel(s.exercise_id)} · ${s.recorded_date}`;
  $("#modal-session-sub").textContent = `Archivo: ${s.original_filename} · Lado analizado: ${m.lado || "--"} · Pose válida: ${m.cuadros_con_pose_pct ?? "--"}%`;

  const repsTable = reps.length
    ? `<table class="data-table"><thead><tr><th>Repetición</th><th>Ángulo pico</th><th>ROM</th><th>Duración</th><th>Estado</th></tr></thead><tbody>
        ${reps
          .map(
            (r, i) => `<tr>
              <td class="mono">R${i + 1}</td>
              <td class="mono">${r.angulo_pico.toFixed(1)}°</td>
              <td class="mono">${r.rom.toFixed(1)}°</td>
              <td class="mono">${r.duracion_s.toFixed(2)} s</td>
              <td>${r.completa ? '<span class="badge badge-success">Completa</span>' : '<span class="badge badge-warning">Incompleta</span>'}</td>
            </tr>`
          )
          .join("")}
      </tbody></table>`
    : `<p class="card-subtitle">No se segmentaron repeticiones individuales con el umbral actual.</p>`;

  const segMeta = seg.area_sujeto_pct != null
    ? `<div class="kpi-strip" style="grid-template-columns:repeat(3,1fr);margin-top:12px;">
        <div class="kpi-box"><div class="kpi-label">Área del sujeto</div><div class="kpi-value num">${seg.area_sujeto_pct.toFixed(1)}%</div></div>
        <div class="kpi-box"><div class="kpi-label">Ruido de fondo</div><div class="kpi-value num">${seg.ruido_fondo_pct.toFixed(2)}%</div></div>
        <div class="kpi-box"><div class="kpi-label">Encuadre completo</div><div class="kpi-value" style="font-size:14px;margin-top:6px;">${seg.toca_borde ? '<span class="badge badge-warning">Cerca del borde</span>' : '<span class="badge badge-success">Correcto</span>'}</div></div>
      </div>`
    : "";

  const autoCls = m.clasificacion_automatica;
  const autoBanner = autoCls
    ? `<div class="summary-banner" style="margin-bottom:14px;">
        <strong>Clasificación biomecánica (${autoCls.confidence_pct}% confianza):</strong> ${esc(autoCls.suggested_exercise_name)} · ${esc(autoCls.reason)}
      </div>`
    : "";

  const exSelectOpts = state.exercises
    .map((e) => `<option value="${e.id}" ${e.id === s.exercise_id ? "selected" : ""}>${esc(e.name)}</option>`)
    .join("");

  $("#modal-session-body").innerHTML = `
    ${autoBanner}
    <div class="kpi-strip">
      <div class="kpi-box"><div class="kpi-label">ROM principal</div><div class="kpi-value num">${m.rom_principal_deg ?? "--"}°</div></div>
      <div class="kpi-box"><div class="kpi-label">Ángulo máx. clínico</div><div class="kpi-value num">${m.angulo_max_clinico_deg ?? "--"}°</div></div>
      <div class="kpi-box"><div class="kpi-label">Repeticiones</div><div class="kpi-value num">${reps.length}</div></div>
      <div class="kpi-box"><div class="kpi-label">Estabilización</div><div class="kpi-value" style="font-size:14px;margin-top:6px;">${s.stabilization?.applied ? `Aplicada (-${s.stabilization.reduction_pct}%)` : "No requerida"}</div></div>
    </div>

    <div class="action-row" style="justify-content:space-between;margin-bottom:14px;">
      <div class="action-row">
        <select id="detail-ex-select" class="input input-sm">${exSelectOpts}</select>
        <button class="btn btn-secondary btn-sm" id="btn-reassign-ex">Actualizar ejercicio</button>
      </div>
      <button class="btn btn-ghost btn-sm" id="btn-delete-session" style="color:var(--danger);">Eliminar sesión</button>
    </div>

    <div class="tabs" id="detail-tabs">
      <button class="tab-btn active" data-tab="video">Video trackeado</button>
      <button class="tab-btn" data-tab="plot">Curva angular</button>
      <button class="tab-btn" data-tab="seg">Silueta PDI (M2)</button>
      <button class="tab-btn" data-tab="reps">Repeticiones (${reps.length})</button>
    </div>

    <div class="tab-pane active" data-pane="video">
      <video class="media-video" controls playsinline src="/api/sessions/${s.id}/media/annotated?t=${Date.now()}"></video>
    </div>
    <div class="tab-pane" data-pane="plot">
      <img class="media-img" src="/api/sessions/${s.id}/media/plot?t=${Date.now()}" alt="Curva angular de la sesión" />
    </div>
    <div class="tab-pane" data-pane="seg">
      <img class="media-img" src="/api/sessions/${s.id}/media/segmentation?t=${Date.now()}" alt="Silueta segmentada PDI" onerror="this.replaceWith(Object.assign(document.createElement('p'),{className:'card-subtitle',textContent:'Vista previa de segmentación no generada para esta sesión.'}))" />
      ${segMeta}
    </div>
    <div class="tab-pane" data-pane="reps">${repsTable}</div>
  `;

  $("#btn-reassign-ex").addEventListener("click", async () => {
    try {
      await api.updateSession(s.id, { exercise_id: $("#detail-ex-select").value });
      toast("Ejercicio actualizado en la sesión");
      await refreshData();
    } catch (err) {
      toast(err.message, true);
    }
  });

  $("#btn-delete-session").addEventListener("click", async () => {
    if (!window.confirm("¿Eliminar esta sesión y sus archivos procesados?")) return;
    try {
      await api.deleteSession(s.id);
      $("#modal-session").classList.add("hidden");
      toast("Sesión eliminada");
      await refreshData();
    } catch (err) {
      toast(err.message, true);
    }
  });

  $("#detail-tabs").querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("#detail-tabs").querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      $("#modal-session-body").querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("active", p.dataset.pane === btn.dataset.tab));
    });
  });

  $("#modal-session").classList.remove("hidden");
}

// ---------------------------------------------------------------------------
// Vista 2: Nueva Sesión (Stepper guiado)
// ---------------------------------------------------------------------------
function setStepperStep(activeStep) {
  $$("#session-stepper .step-card").forEach((card) => {
    const n = Number(card.dataset.step);
    card.classList.toggle("done", n < activeStep);
    card.classList.toggle("active", n === activeStep);
  });
}

function resetNewSessionForm() {
  state.selectedFile = null;
  const inp = $("#ns-file");
  if (inp) inp.value = "";
  const title = $("#dropzone-title");
  if (title) title.textContent = "Arrastra el video aquí o haz clic para seleccionarlo";
  const btnUp = $("#btn-upload-process");
  if (btnUp) {
    btnUp.disabled = true;
    btnUp.textContent = "Subir y analizar video";
  }
  const btnSample = $("#btn-use-sample");
  if (btnSample) {
    btnSample.disabled = false;
    btnSample.textContent = "Probar con video de ejemplo";
  }
  $("#job-progress-card")?.classList.add("hidden");
  $("#session-result-card")?.classList.add("hidden");
  setStepperStep(1);
}

function setupDropzone(dzId, inputId, titleId, onFile) {
  const dz = $(dzId);
  const inp = $(inputId);
  const assign = (file) => {
    onFile(file);
    $(titleId).textContent = file
      ? `Archivo listo: ${file.name} (${(file.size / 1e6).toFixed(1)} MB)`
      : "Arrastra el video aquí o haz clic para seleccionarlo";
  };
  const openPicker = () => {
    inp.value = "";
    inp.click();
  };
  dz.addEventListener("click", openPicker);
  dz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") openPicker(); });
  inp.addEventListener("change", () => assign(inp.files[0] || null));
  dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    if (e.dataTransfer.files[0]) assign(e.dataTransfer.files[0]);
  });
}

async function runSessionPipeline(uploadFn) {
  if (state.activeJobRunning) return;
  state.activeJobRunning = true;
  setStepperStep(3);

  const btnUp = $("#btn-upload-process");
  const btnSample = $("#btn-use-sample");
  btnUp.disabled = true;
  btnSample.disabled = true;
  btnUp.textContent = "Procesando...";

  const progCard = $("#job-progress-card");
  const resCard = $("#session-result-card");
  progCard.classList.remove("hidden");
  resCard.classList.add("hidden");

  $("#job-progress-bar").style.width = "5%";
  $("#job-pct-label").textContent = "5%";
  $("#job-stage-label").textContent = "Subiendo y validando protocolo...";
  $("#job-message").textContent = "";

  try {
    const session = await uploadFn();
    const job = await api.processSession(session.id, {
      stabilize_mode: $("#ns-stabilize").value,
      segmentation_preset: $("#ns-seg-preset").value,
      checklist: {
        sagittal_plane: $("#chk-sagittal").checked,
        full_body_visible: $("#chk-fullbody").checked,
        fixed_distance_25m: $("#chk-distance").checked,
        clear_background: $("#chk-bg").checked,
        even_lighting: $("#chk-light").checked,
      },
    });

    while (true) {
      const cur = await api.getJob(job.job_id);
      $("#job-progress-bar").style.width = `${cur.progress_pct}%`;
      $("#job-pct-label").textContent = `${cur.progress_pct}%`;
      $("#job-stage-label").textContent = cur.message || cur.stage;
      if (cur.status === "completed") break;
      if (cur.status === "failed") throw new Error(cur.error || "Falló el análisis");
      await new Promise((r) => setTimeout(r, 800));
    }

    const done = await api.getSession(session.id);
    setStepperStep(4);
    toast("Sesión procesada y guardada");
    await refreshData();

    // Limpiar archivo ya procesado para permitir registrar una nueva sesión de inmediato
    state.selectedFile = null;
    $("#ns-file").value = "";
    $("#dropzone-title").textContent = "Arrastra un nuevo video aquí o haz clic para seleccionarlo";

    const m = done.metrics || {};
    resCard.innerHTML = `
      <div class="card-header">
        <div>
          <h2 class="card-title">3. Resultado de la sesión</h2>
          <p class="card-subtitle">ROM ${m.rom_principal_deg ?? "--"}° · ${(m.repeticiones || []).length} repetición(es) · Pose válida ${m.cuadros_con_pose_pct ?? "--"}%</p>
        </div>
        <button class="btn btn-secondary btn-sm" id="btn-open-full-result">Abrir detalle completo</button>
      </div>
      <video class="media-video" controls playsinline src="/api/sessions/${done.id}/media/annotated?t=${Date.now()}"></video>
      <div class="action-row" style="margin-top:12px;">
        <button class="btn btn-primary btn-sm" id="btn-register-another">Registrar otra sesión</button>
        <button class="btn btn-secondary btn-sm" id="btn-go-cmp-after">Ir al comparador</button>
      </div>
    `;
    resCard.classList.remove("hidden");
    $("#btn-open-full-result").addEventListener("click", () => openSessionDetailModal(done.id));
    $("#btn-register-another").addEventListener("click", resetNewSessionForm);
    $("#btn-go-cmp-after").addEventListener("click", () => switchView("comparator"));
  } catch (err) {
    toast(err.message, true);
    $("#job-stage-label").textContent = "No se pudo completar el análisis";
    $("#job-message").textContent = err.message;
  } finally {
    state.activeJobRunning = false;
    btnUp.textContent = "Subir y analizar video";
    btnUp.disabled = !state.selectedFile;
    btnSample.disabled = false;
  }
}

// ---------------------------------------------------------------------------
// Vista 3: Comparador Inter-sesión (con reproducción animada + líneas guía)
// ---------------------------------------------------------------------------
async function refreshComparatorSelectors() {
  const pid = $("#cmp-patient").value || state.selectedPatientId;
  if (!pid) return;
  const sessions = (await api.listSessions(pid)).filter((s) => s.status === "completed");
  state.comparatorSessions = sessions;

  const opts = sessions
    .map((s) => `<option value="${s.id}">${s.recorded_date} · ${esc(exerciseLabel(s.exercise_id))} (ROM ${s.metrics.rom_principal_deg ?? "--"}°)</option>`)
    .join("");
  $("#cmp-ref").innerHTML = opts || `<option value="">Sin sesiones analizadas</option>`;
  $("#cmp-act").innerHTML = opts || `<option value="">Sin sesiones analizadas</option>`;

  if (sessions.length >= 2) {
    // Preferir automáticamente dos sesiones del mismo ejercicio para evitar comparaciones cruzadas
    let chosenRef = sessions[sessions.length - 1];
    let chosenAct = sessions[0];
    const byEx = new Map();
    for (const s of sessions) {
      if (!byEx.has(s.exercise_id)) byEx.set(s.exercise_id, []);
      byEx.get(s.exercise_id).push(s);
    }
    for (const group of byEx.values()) {
      if (group.length >= 2) {
        chosenAct = group[0];
        chosenRef = group[group.length - 1];
        break;
      }
    }
    $("#cmp-ref").value = chosenRef.id;
    $("#cmp-act").value = chosenAct.id;
  }
  updateRepSelectors();
}

function updateRepSelectors() {
  const fillReps = (sesSelectId, repSelectId) => {
    const sid = $(sesSelectId).value;
    const ses = state.comparatorSessions.find((s) => s.id === sid);
    const reps = ses?.metrics?.repeticiones || [];
    const opts = [`<option value="">Promedio (${reps.length} rep.)</option>`].concat(
      reps.map((r, i) => `<option value="${i + 1}">R${i + 1} (${r.rom.toFixed(0)}°)</option>`)
    );
    $(repSelectId).innerHTML = opts.join("");
  };
  fillReps("#cmp-ref", "#cmp-rep-ref");
  fillReps("#cmp-act", "#cmp-rep-act");
}

function stopPlayback() {
  if (state.playTimer) {
    clearInterval(state.playTimer);
    state.playTimer = null;
  }
  const btn = $("#btn-cmp-play");
  if (btn) btn.textContent = "Reproducir";
}

function togglePlayback() {
  if (state.playTimer) {
    stopPlayback();
    return;
  }
  $("#btn-cmp-play").textContent = "Pausar";
  state.playTimer = setInterval(() => {
    state.cyclePct = (state.cyclePct + 5) % 105;
    $("#cmp-scrubber").value = String(state.cyclePct);
    $("#cmp-cycle-pct").textContent = `${state.cyclePct}%`;
    if (state.currentComparison) {
      renderSkeletonStage(state.currentComparison);
      renderCurveSvg(state.currentComparison, $("#cmp-angle-select").value);
    }
  }, 180);
}

function renderComparison(comp) {
  stopPlayback();
  state.currentComparison = comp;
  state.cyclePct = 50;
  $("#cmp-scrubber").value = "50";
  $("#cmp-cycle-pct").textContent = "50%";

  $("#comparison-empty").classList.add("hidden");
  $("#comparison-output").classList.remove("hidden");
  $("#cmp-summary").textContent = comp.summary;
  $("#leg-ref").textContent = comp.ref_label;
  $("#leg-act").textContent = comp.act_label;
  $("#vid-ref-label").textContent = comp.ref_label;
  $("#vid-act-label").textContent = comp.act_label;
  $("#cmp-notes").value = comp.clinical_notes || "";

  $("#cmp-video-ref").src = `/api/sessions/${comp.ref_session_id}/media/annotated`;
  $("#cmp-video-act").src = `/api/sessions/${comp.act_session_id}/media/annotated`;

  $("#cmp-metrics-body").innerHTML = comp.metrics
    .map(
      (m) => `
      <tr>
        <td>${esc(m.nombre)}</td>
        <td class="mono">${m.ref.toFixed(1)} ${m.unidad}</td>
        <td class="mono">${m.act.toFixed(1)} ${m.unidad}</td>
        <td class="mono">${m.dif >= 0 ? "+" : ""}${m.dif.toFixed(1)} ${m.unidad} (${m.delta_pct >= 0 ? "+" : ""}${m.delta_pct.toFixed(1)}%)</td>
        <td>${m.alerta ? '<span class="badge badge-danger">Alerta &gt;10%</span>' : '<span class="badge badge-success">Normal</span>'}</td>
      </tr>`
    )
    .join("");

  const angles = Object.keys(comp.curves || {});
  $("#cmp-angle-select").innerHTML = angles.map((a) => `<option value="${a}">${ANGLE_NAMES[a] || a}</option>`).join("");
  if (angles.length) renderCurveSvg(comp, angles[0]);
  renderSkeletonStage(comp);
}

function findNearestPose(poses, pct) {
  if (!poses || !poses.length) return null;
  return poses.reduce((best, cur) => (Math.abs(cur.pct - pct) < Math.abs(best.pct - pct) ? cur : best), poses[0]);
}

function renderSkeletonStage(comp) {
  const isVideos = state.skelMode === "videos";
  $("#cmp-skeleton-stage").classList.toggle("hidden", isVideos);
  $("#cmp-playback-bar").classList.toggle("hidden", isVideos);
  $("#cmp-videos-stage").classList.toggle("hidden", !isVideos);
  if (isVideos) return;

  const order = ["hombro", "cadera", "rodilla", "tobillo", "pie"];
  const refPose = findNearestPose(comp.skeletons?.ref, state.cyclePct);
  const actPose = findNearestPose(comp.skeletons?.act, state.cyclePct);
  const w = 560, h = 250;

  const drawGuides = (cx) =>
    state.showGuides
      ? `<line x1="${cx}" y1="16" x2="${cx}" y2="${h - 18}" stroke="rgba(255,255,255,0.16)" stroke-dasharray="4 4"/>
         <line x1="${cx - 85}" y1="120" x2="${cx + 85}" y2="120" stroke="rgba(255,255,255,0.12)" stroke-dasharray="3 4"/>`
      : "";

  const drawChain = (pose, cx, cy, scale, color) => {
    if (!pose) return "";
    const pts = order.map((k) => pose.puntos?.[k]).filter(Boolean);
    if (pts.length < 2) return "";
    const coords = pts.map(([x, y]) => [cx + x * scale, cy - y * scale]);
    const poly = coords.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(" ");
    const dots = coords.map(([x, y]) => `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="4" fill="${color}" stroke="#0d161a" stroke-width="1.5" />`).join("");
    return `<polyline fill="none" stroke="${color}" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round" points="${poly}" />${dots}`;
  };

  let inner = "";
  if (state.skelMode === "overlay") {
    inner += drawGuides(w / 2);
    inner += drawChain(refPose, w / 2, 120, 92, "#2dd4bf");
    inner += drawChain(actPose, w / 2, 120, 92, "#f97316");
    inner += `<text x="${w / 2}" y="${h - 8}" text-anchor="middle" font-size="11.5" fill="#8ea4ab">Instante del ciclo: ${state.cyclePct}%</text>`;
  } else {
    inner += drawGuides(150) + drawGuides(410);
    inner += `<line x1="${w / 2}" y1="12" x2="${w / 2}" y2="${h - 12}" stroke="rgba(255,255,255,0.10)"/>`;
    inner += drawChain(refPose, 150, 120, 88, "#2dd4bf");
    inner += drawChain(actPose, 410, 120, 88, "#f97316");
    inner += `<text x="150" y="22" text-anchor="middle" font-size="11.5" font-weight="600" fill="#2dd4bf">Base (${state.cyclePct}%)</text>`;
    inner += `<text x="410" y="22" text-anchor="middle" font-size="11.5" font-weight="600" fill="#f97316">Actual (${state.cyclePct}%)</text>`;
  }

  $("#cmp-skeleton-stage").innerHTML = `<svg viewBox="0 0 ${w} ${h}" width="100%" height="250">${inner}</svg>`;
}

function renderCurveSvg(comp, angleKey) {
  const c = comp.curves?.[angleKey];
  if (!c) return;
  const w = 480, h = 240, padL = 40, padR = 16, padT = 16, padB = 30;
  const allVals = [...c.ref, ...c.act].filter((v) => v != null);
  const lo = allVals.length ? Math.floor((Math.min(...allVals) - 8) / 10) * 10 : 0;
  const hi = allVals.length ? Math.ceil((Math.max(...allVals) + 8) / 10) * 10 : 180;
  const span = Math.max(20, hi - lo);

  const mapX = (pct) => padL + (pct / 100) * (w - padL - padR);
  const mapY = (v) => h - padB - ((v - lo) / span) * (h - padT - padB);
  const toPath = (arr) => arr.map((v, i) => (v == null ? null : `${mapX(i).toFixed(1)},${mapY(v).toFixed(1)}`)).filter(Boolean).join(" ");

  const grid = [0, 0.5, 1]
    .map((f) => {
      const y = h - padB - f * (h - padT - padB);
      const v = Math.round(lo + f * span);
      return `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3 3"/><text x="4" y="${y + 4}" font-size="11" fill="#64748b">${v}°</text>`;
    })
    .join("");

  const cx = mapX(state.cyclePct);
  const cursor = `<line x1="${cx}" y1="${padT}" x2="${cx}" y2="${h - padB}" stroke="#0f172a" stroke-width="1.2" stroke-dasharray="3 3" opacity="0.5"/>`;

  $("#cmp-curve-svg").innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" width="100%" height="240">
      ${grid}
      <polyline fill="none" stroke="#0f766e" stroke-width="2.6" points="${toPath(c.ref)}" />
      <polyline fill="none" stroke="#dc2626" stroke-width="2.6" points="${toPath(c.act)}" />
      ${cursor}
      <text x="${mapX(0)}" y="${h - 8}" font-size="11" fill="#64748b">0%</text>
      <text x="${mapX(50) - 10}" y="${h - 8}" font-size="11" fill="#64748b">50%</text>
      <text x="${mapX(100) - 24}" y="${h - 8}" font-size="11" fill="#64748b">100%</text>
    </svg>`;
  $("#cmp-dtw-caption").textContent = `Diferencia promedio alineada (DTW): ${c.dtw_deg}°`;
}

// ---------------------------------------------------------------------------
// Vista 4: Ejercicios
// ---------------------------------------------------------------------------
function renderExercises() {
  $("#exercises-grid").innerHTML = state.exercises
    .map(
      (ex) => `
      <div class="card" data-ex-id="${ex.id}">
        <div class="card-header" style="margin-bottom:12px;">
          <strong class="mono" style="font-size:12.5px;">${esc(ex.id)}</strong>
          ${ex.verified_by_kinesiologist ? '<span class="badge badge-success">Validado</span>' : '<span class="badge badge-warning">Pendiente de validar</span>'}
        </div>
        <div class="form-stack">
          <label class="field">
            <span>Nombre clínico</span>
            <input class="input ex-name" value="${esc(ex.name)}" />
          </label>
          <label class="field">
            <span>Articulación principal</span>
            <select class="input ex-angle">
              ${Object.entries(ANGLE_NAMES).map(([k, v]) => `<option value="${k}" ${ex.primary_angle === k ? "selected" : ""}>${v}</option>`).join("")}
            </select>
          </label>
          <button class="btn btn-primary btn-sm ex-save">Confirmar y validar</button>
        </div>
      </div>`
    )
    .join("");

  $$(".ex-save").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const card = btn.closest(".card");
      try {
        await api.updateExercise(card.dataset.exId, {
          name: card.querySelector(".ex-name").value.trim(),
          primary_angle: card.querySelector(".ex-angle").value,
          verified_by_kinesiologist: true,
        });
        toast("Ejercicio validado");
        await refreshData();
      } catch (err) {
        toast(err.message, true);
      }
    });
  });
}

// ---------------------------------------------------------------------------
// Modo Portal Paciente
// ---------------------------------------------------------------------------
async function refreshPortal() {
  const pid = state.selectedPatientId;
  if (!pid) return;
  const hist = await api.getPatientHistory(pid);
  const completed = hist.sessions.filter((s) => s.status === "completed");
  const doneExercises = new Set(completed.map((s) => s.exercise_id));

  $("#portal-greeting").textContent = `Hola, ${hist.patient.first_name}`;

  const assigned = state.exercises.slice(0, 3);
  $("#portal-routines").innerHTML = assigned
    .map((ex) => {
      const isDone = doneExercises.has(ex.id);
      return `
        <div class="routine-item">
          <div>
            <div style="font-weight:650;">${esc(ex.name)}</div>
            <div class="card-subtitle">3 series · 10 repeticiones · Plano lateral</div>
          </div>
          ${isDone ? '<span class="badge badge-success">Completado</span>' : '<span class="badge badge-warning">Pendiente</span>'}
        </div>`;
    })
    .join("");

  const body = $("#portal-progress-body");
  if (!completed.length) {
    body.innerHTML = `<div class="empty-state"><h3>Sin sesiones evaluadas aún</h3><p>Cuando envíes tu primera grabación podrás ver tu rango de movimiento y video aquí.</p></div>`;
    return;
  }

  const latest = completed[0];
  body.innerHTML = `
    <div class="kpi-strip" style="grid-template-columns:repeat(3,1fr);">
      <div class="kpi-box"><div class="kpi-label">Sesiones enviadas</div><div class="kpi-value num">${completed.length}</div></div>
      <div class="kpi-box"><div class="kpi-label">Último rango</div><div class="kpi-value num">${latest.metrics.rom_principal_deg ?? "--"}°</div></div>
      <div class="kpi-box"><div class="kpi-label">Repeticiones</div><div class="kpi-value num">${(latest.metrics.repeticiones || []).length}</div></div>
    </div>
    ${renderRomEvolutionSvg(hist.timeline)}
    <div class="list-stack" style="margin-top:14px;">
      ${completed
        .slice(0, 4)
        .map(
          (s) => `
        <div class="routine-item">
          <div>
            <div style="font-weight:600;">${esc(s.recorded_date)} · ${esc(exerciseLabel(s.exercise_id))}</div>
            <div class="card-subtitle">ROM ${s.metrics.rom_principal_deg ?? "--"}° · ${(s.metrics.repeticiones || []).length} repeticiones</div>
          </div>
          <button class="btn btn-secondary btn-sm btn-portal-detail" data-sid="${s.id}">Ver resultado</button>
        </div>`
        )
        .join("")}
    </div>
  `;

  $$(".btn-portal-detail").forEach((b) => b.addEventListener("click", () => openSessionDetailModal(b.dataset.sid)));
}

// ---------------------------------------------------------------------------
// Inicialización
// ---------------------------------------------------------------------------
async function init() {
  $("#ns-date").value = new Date().toISOString().slice(0, 10);

  $$(".nav-item").forEach((b) => b.addEventListener("click", () => switchView(b.dataset.view)));
  $$("[data-goto]").forEach((b) => b.addEventListener("click", () => switchView(b.dataset.goto)));
  $$(".role-btn").forEach((b) => b.addEventListener("click", () => setRole(b.dataset.role)));

  $("#global-patient-select").addEventListener("change", (e) => setGlobalPatient(e.target.value));
  $("#ns-patient").addEventListener("change", (e) => setGlobalPatient(e.target.value));
  $("#cmp-patient").addEventListener("change", (e) => setGlobalPatient(e.target.value));
  $("#patient-search").addEventListener("input", renderPatientsList);

  $$("#status-filters .pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      $$("#status-filters .pill").forEach((p) => p.classList.toggle("active", p === pill));
      state.statusFilter = pill.dataset.status;
      renderPatientsList();
    });
  });

  // Modales
  $("#btn-open-new-patient").addEventListener("click", () => $("#modal-patient").classList.remove("hidden"));
  $("#btn-open-new-exercise").addEventListener("click", () => $("#modal-exercise").classList.remove("hidden"));
  $$("[data-close-modal]").forEach((el) =>
    el.addEventListener("click", () => $(`#${el.dataset.closeModal}`).classList.add("hidden"))
  );

  $("#form-new-exercise").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const ang = $("#ne-angle").value;
      const extras = ["rodilla", "cadera", "hombro", "codo", "tronco"].filter((a) => a !== ang).slice(0, 2);
      const created = await api.createExercise({
        name: $("#ne-name").value.trim(),
        primary_angle: ang,
        extra_angles: extras,
        verified_by_kinesiologist: true,
        description: $("#ne-desc").value.trim(),
      });
      $("#modal-exercise").classList.add("hidden");
      e.target.reset();
      toast(`Ejercicio "${created.name}" creado`);
      await refreshData();
    } catch (err) {
      toast(err.message, true);
    }
  });

  $("#form-new-patient").addEventListener("submit", async (e) => {
    e.preventDefault();
    try {
      const created = await api.createPatient({
        first_name: $("#np-name").value.trim(),
        diagnosis: $("#np-diagnosis").value.trim() || "Evaluación kinesiológica general",
        age: $("#np-age").value ? Number($("#np-age").value) : null,
      });
      $("#modal-patient").classList.add("hidden");
      e.target.reset();
      state.selectedPatientId = created.id;
      toast(`Paciente ${created.first_name} registrado`);
      await refreshData();
    } catch (err) {
      toast(err.message, true);
    }
  });

  // Nueva sesión
  setupDropzone("#dropzone", "#ns-file", "#dropzone-title", (file) => {
    state.selectedFile = file;
    $("#btn-upload-process").disabled = !file;
    setStepperStep(file ? 2 : 1);
  });

  $("#btn-upload-process").addEventListener("click", () => {
    if (!state.selectedFile) return;
    runSessionPipeline(() => {
      const fd = new FormData();
      fd.append("patient_id", $("#ns-patient").value);
      fd.append("exercise_id", $("#ns-exercise").value);
      fd.append("recorded_date", $("#ns-date").value);
      fd.append("file", state.selectedFile);
      return api.uploadSession(fd);
    });
  });

  $("#btn-use-sample").addEventListener("click", () => {
    runSessionPipeline(() => {
      const fd = new FormData();
      fd.append("patient_id", $("#ns-patient").value);
      fd.append("exercise_id", $("#ns-exercise").value);
      fd.append("recorded_date", $("#ns-date").value);
      fd.append("sample_name", "sentadilla_sesion1.mp4");
      return api.createSampleSession(fd);
    });
  });

  // Portal Paciente subida directa
  setupDropzone("#portal-dropzone", "#portal-file", "#portal-dropzone-title", (file) => {
    state.portalFile = file;
    $("#btn-portal-upload").disabled = !file;
  });

  $("#btn-portal-upload").addEventListener("click", async () => {
    if (!state.portalFile || !state.selectedPatientId || state.activeJobRunning) return;
    state.activeJobRunning = true;
    const btn = $("#btn-portal-upload");
    btn.disabled = true;
    btn.textContent = "Enviando y analizando...";
    const prog = $("#portal-progress");
    prog.classList.remove("hidden");
    $("#portal-bar").style.width = "10%";
    $("#portal-pct").textContent = "10%";
    $("#portal-stage").textContent = "Enviando grabación...";
    try {
      const fd = new FormData();
      fd.append("patient_id", state.selectedPatientId);
      fd.append("exercise_id", $("#portal-exercise").value);
      fd.append("recorded_date", new Date().toISOString().slice(0, 10));
      fd.append("file", state.portalFile);
      const ses = await api.uploadSession(fd);
      const job = await api.processSession(ses.id, { stabilize_mode: "auto", segmentation_preset: "auto" });
      while (true) {
        const cur = await api.getJob(job.job_id);
        $("#portal-bar").style.width = `${cur.progress_pct}%`;
        $("#portal-pct").textContent = `${cur.progress_pct}%`;
        $("#portal-stage").textContent = cur.message || cur.stage;
        if (cur.status === "completed") break;
        if (cur.status === "failed") throw new Error(cur.error || "Error al procesar el video");
        await new Promise((r) => setTimeout(r, 800));
      }
      toast("Video enviado y analizado");
      state.portalFile = null;
      $("#portal-file").value = "";
      $("#portal-dropzone-title").textContent = "Selecciona o arrastra tu video aquí";
      await refreshData();
      setTimeout(() => prog.classList.add("hidden"), 1200);
    } catch (err) {
      toast(err.message, true);
    } finally {
      state.activeJobRunning = false;
      btn.textContent = "Enviar al kinesiólogo";
      btn.disabled = !state.portalFile;
    }
  });

  // Comparador
  $("#cmp-ref").addEventListener("change", updateRepSelectors);
  $("#cmp-act").addEventListener("change", updateRepSelectors);
  $("#btn-run-compare").addEventListener("click", async () => {
    const refId = $("#cmp-ref").value;
    const actId = $("#cmp-act").value;
    if (!refId || !actId) return toast("Selecciona dos sesiones analizadas", true);
    try {
      const comp = await api.createComparison({
        ref_session_id: refId,
        act_session_id: actId,
        rep_ref: $("#cmp-rep-ref").value ? Number($("#cmp-rep-ref").value) : null,
        rep_act: $("#cmp-rep-act").value ? Number($("#cmp-rep-act").value) : null,
      });
      renderComparison(comp);
      toast("Comparación generada");
    } catch (err) {
      toast(err.message, true);
    }
  });

  $$("[data-skel-mode]").forEach((btn) => {
    btn.addEventListener("click", () => {
      $$("[data-skel-mode]").forEach((b) => b.classList.toggle("active", b === btn));
      state.skelMode = btn.dataset.skelMode;
      if (state.currentComparison) renderSkeletonStage(state.currentComparison);
    });
  });

  $("#cmp-show-guides").addEventListener("change", (e) => {
    state.showGuides = e.target.checked;
    if (state.currentComparison) renderSkeletonStage(state.currentComparison);
  });

  $("#btn-cmp-play").addEventListener("click", togglePlayback);
  $("#cmp-scrubber").addEventListener("input", (e) => {
    stopPlayback();
    state.cyclePct = Number(e.target.value);
    $("#cmp-cycle-pct").textContent = `${state.cyclePct}%`;
    if (state.currentComparison) {
      renderSkeletonStage(state.currentComparison);
      renderCurveSvg(state.currentComparison, $("#cmp-angle-select").value);
    }
  });

  $("#cmp-angle-select").addEventListener("change", (e) => {
    if (state.currentComparison) renderCurveSvg(state.currentComparison, e.target.value);
  });

  $("#btn-save-notes").addEventListener("click", async () => {
    if (!state.currentComparison) return;
    try {
      state.currentComparison = await api.saveComparisonNotes(state.currentComparison.id, $("#cmp-notes").value);
      toast("Observación clínica guardada");
    } catch (err) {
      toast(err.message, true);
    }
  });

  $("#btn-export-report").addEventListener("click", () => {
    if (!state.currentComparison) return;
    window.open(`/api/comparisons/${state.currentComparison.id}/report`, "_blank");
  });

  await refreshData();
}

init().catch((err) => toast(`Error iniciando KinePose: ${err.message}`, true));
