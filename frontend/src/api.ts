// Typed client for the SECUENCE Django + DRF API (proxied via Vite /api -> 127.0.0.1:8000)

export interface AuthUser {
  username: string;
  is_staff: boolean;
}

export interface Paginated<T> {
  count: number;
  next: string | null;
  previous: string | null;
  results: T[];
}

export interface OverviewMetrics {
  events_total: number;
  anomalous_events: number;
  malicious_predicted_events: number;
  incidents_total: number;
  intel_documents_total: number;
  reports_total: number;
  feedback_total: number;
  model_runs_total: number;
  predicted_class_counts: Record<string, number>;
  incident_status_counts: Record<string, number>;
  metrics_source: string;
}

export interface ShapFeature {
  feature: string;
  shap_value: number;
}

export interface SecurityEvent {
  event_id: string;
  capture_session: string;
  row_index: number;
  destination_port: number | null;
  anomaly_score: number | null;
  is_anomalous: boolean;
  anomaly_is_calibrated: boolean;
  predicted_class: string;
  top_model_score: number | null;
  is_malicious_pred: boolean;
  classifier_is_probability_calibrated: boolean;
  shap_top_features: ShapFeature[];
  shap_is_causal: boolean;
  incident_id: string | null;
  created_at: string;
}

export interface AnalystFeedback {
  id: number;
  incident_ref: string;
  analyst: string | null;
  decision: "confirmed_malicious" | "false_positive" | "needs_more_data" | "resolved";
  notes: string;
  created_at: string;
}

export interface InvestigationReportPayload {
  summary: string;
  observations: string[];
  model_predictions: string[];
  retrieved_facts: Array<{
    source_id: string;
    parent_document_id: string;
    title: string;
    source_name: string;
    source_url: string;
    fact_excerpt: string;
  }>;
  hypotheses: string[];
  potential_impact: string;
  recommended_defensive_steps: string[];
  missing_evidence: string[];
  insufficient_evidence: boolean;
  confirmed_attack: boolean;
  resolved_citations: Record<string, string>;
  rejected_citations: string[];
  prompt_injection_warnings: Array<{
    source_id: string;
    pattern: string;
    matched_snippet: string;
  }>;
  validation_warnings: string[];
  epistemic_notice?: string;
}

export interface InvestigationReportRecord {
  investigation_id: string;
  incident_id: string | null;
  context_hash: string;
  generator_mode: string;
  is_llm_generated: boolean;
  summary: string;
  insufficient_evidence: boolean;
  confirmed_attack: boolean;
  report_payload: InvestigationReportPayload;
  created_by: string | null;
  created_at: string;
}

export interface Incident {
  incident_id: string;
  rule_id: string;
  rationale: string;
  status: "candidate_unverified" | "confirmed_malicious" | "false_positive" | "resolved";
  capture_session: string;
  predicted_classes: string[];
  event_count: number;
  destination_ports: number[];
  max_anomaly_score: number | null;
  hypothesised_techniques: string[];
  candidate_mitigations: string[];
  confidence_note: string;
  feedback_count: number;
  created_at: string;
}

export interface IncidentDetail extends Incident {
  sample_events: SecurityEvent[];
  feedback: AnalystFeedback[];
  reports: InvestigationReportRecord[];
}

export interface IntelResult {
  document_id?: string;
  parent_document_id?: string;
  chunk_id?: string;
  doc_type: string;
  title: string;
  excerpt?: string;
  text?: string;
  source_name: string;
  source_url: string;
  source_version?: string;
  score?: number;
  bm25_score?: number;
}

export interface IntelSearchResponse {
  query: string;
  mode: string;
  latency_ms: number;
  results: IntelResult[];
}

export interface ModelRun {
  run_id: string;
  phase: string;
  model_name: string;
  model_version: string;
  dataset_name: string;
  metrics_json: Record<string, unknown>;
  is_calibrated: boolean;
  created_at: string;
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

const TOKEN_STORAGE_KEY = "secuence_auth_token";

export function getStoredToken(): string | null {
  try {
    return window.sessionStorage.getItem(TOKEN_STORAGE_KEY);
  } catch {
    return null;
  }
}

export function setStoredToken(token: string | null): void {
  try {
    if (token) {
      window.sessionStorage.setItem(TOKEN_STORAGE_KEY, token);
    } else {
      window.sessionStorage.removeItem(TOKEN_STORAGE_KEY);
    }
  } catch {
    // Ignore storage errors in restricted browsing contexts.
  }
}

async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const token = getStoredToken();
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    ...(init.headers as Record<string, string> | undefined),
  };
  if (token) {
    headers.Authorization = `Token ${token}`;
  }
  const res = await fetch(path, { ...init, headers });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const body = (await res.json()) as { detail?: string };
      if (body && typeof body.detail === "string") {
        detail = body.detail;
      }
    } catch {
      // Keep default status detail.
    }
    throw new ApiError(res.status, detail);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => request<{ status: string; database_connected: boolean }>("/api/health/"),
  login: (username: string, password: string) =>
    request<{ token: string; username: string; is_staff: boolean }>("/api/auth/token/", {
      method: "POST",
      body: JSON.stringify({ username, password }),
    }),
  me: () => request<AuthUser>("/api/auth/me/"),
  overview: () => request<OverviewMetrics>("/api/overview/"),
  events: (params?: { predicted_class?: string; is_anomalous?: string }) => {
    const q = new URLSearchParams();
    if (params?.predicted_class) q.set("predicted_class", params.predicted_class);
    if (params?.is_anomalous) q.set("is_anomalous", params.is_anomalous);
    const qs = q.toString();
    return request<Paginated<SecurityEvent>>(`/api/events/${qs ? `?${qs}` : ""}`);
  },
  eventDetail: (eventId: string) =>
    request<SecurityEvent>(`/api/events/${encodeURIComponent(eventId)}/`),
  incidents: (statusFilter?: string) =>
    request<Paginated<Incident>>(
      `/api/incidents/${statusFilter ? `?status=${encodeURIComponent(statusFilter)}` : ""}`
    ),
  incidentDetail: (incidentId: string) =>
    request<IncidentDetail>(`/api/incidents/${encodeURIComponent(incidentId)}/`),
  intelSearch: (q: string, docType?: string) => {
    const params = new URLSearchParams();
    if (q.trim()) params.set("q", q.trim());
    if (docType) params.set("doc_type", docType);
    const qs = params.toString();
    return request<IntelSearchResponse>(`/api/intel/${qs ? `?${qs}` : ""}`);
  },
  reports: () => request<Paginated<InvestigationReportRecord>>("/api/reports/"),
  generateReport: (payload: { question: string; incident_id?: string; top_k?: number }) =>
    request<InvestigationReportRecord>("/api/reports/generate/", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  submitFeedback: (payload: {
    incident_id: string;
    decision: AnalystFeedback["decision"];
    notes: string;
  }) =>
    request<AnalystFeedback>("/api/feedback/", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  modelRuns: () => request<Paginated<ModelRun>>("/api/model-runs/"),
};
