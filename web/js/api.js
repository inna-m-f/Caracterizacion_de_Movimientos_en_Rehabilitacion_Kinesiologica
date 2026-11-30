/** Cliente REST centralizado para el backend local FastAPI de KinePose. */

async function request(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    let detail = `Error HTTP ${res.status}`;
    try {
      const data = await res.json();
      if (data.detail) detail = typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail);
    } catch { /* ignore */ }
    throw new Error(detail);
  }
  const ct = res.headers.get("content-type") || "";
  return ct.includes("application/json") ? res.json() : res.text();
}

export const api = {
  health: () => request("/api/health"),
  listPatients: (q = "") => request(`/api/patients${q ? `?q=${encodeURIComponent(q)}` : ""}`),
  createPatient: (body) => request("/api/patients", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }),
  getPatientHistory: (id) => request(`/api/patients/${id}/history`),

  listExercises: () => request("/api/exercises"),
  createExercise: (body) => request("/api/exercises", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }),
  updateExercise: (id, body) => request(`/api/exercises/${id}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }),

  listSessions: (patientId = "") => request(`/api/sessions${patientId ? `?patient_id=${patientId}` : ""}`),
  getSession: (id) => request(`/api/sessions/${id}`),
  updateSession: (id, body) => request(`/api/sessions/${id}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }),
  deleteSession: (id) => request(`/api/sessions/${id}`, { method: "DELETE" }),
  uploadSession: (formData) => request("/api/sessions/upload", { method: "POST", body: formData }),
  createSampleSession: (formData) => request("/api/sessions/from-sample", { method: "POST", body: formData }),
  processSession: (id, body) => request(`/api/sessions/${id}/process`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }),
  getJob: (jobId) => request(`/api/jobs/${jobId}`),

  createComparison: (body) => request("/api/comparisons", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  }),
  saveComparisonNotes: (id, clinical_notes) => request(`/api/comparisons/${id}/notes`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ clinical_notes }),
  }),
};
