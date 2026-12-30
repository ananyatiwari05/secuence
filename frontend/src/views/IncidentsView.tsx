import { useCallback, useEffect, useState, type FormEvent } from "react";
import { api, type AnalystFeedback, type Incident, type IncidentDetail } from "../api";
import { EmptyState, ErrorState, LoadingState, StatusBadge } from "../components/States";

export function IncidentsView() {
  const [incidents, setIncidents] = useState<Incident[]>([]);
  const [detail, setDetail] = useState<IncidentDetail | null>(null);
  const [decision, setDecision] = useState<AnalystFeedback["decision"]>("needs_more_data");
  const [notes, setNotes] = useState("");
  const [feedbackStatus, setFeedbackStatus] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const loadList = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.incidents();
      setIncidents(res.results);
      if (res.results.length > 0) {
        const firstDetail = await api.incidentDetail(res.results[0].incident_id);
        setDetail(firstDetail);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load incidents.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadList();
  }, [loadList]);

  async function selectIncident(id: string) {
    setFeedbackStatus(null);
    try {
      setDetail(await api.incidentDetail(id));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load incident detail.");
    }
  }

  async function handleFeedbackSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    if (!detail) return;
    setFeedbackStatus(null);
    try {
      await api.submitFeedback({
        incident_id: detail.incident_id,
        decision,
        notes: notes.trim(),
      });
      setNotes("");
      setFeedbackStatus(`Recorded analyst decision: ${decision}.`);
      const refreshed = await api.incidentDetail(detail.incident_id);
      setDetail(refreshed);
      const list = await api.incidents();
      setIncidents(list.results);
    } catch (err) {
      setFeedbackStatus(err instanceof Error ? err.message : "Failed to save feedback.");
    }
  }

  if (loading) return <LoadingState label="correlated incidents" />;
  if (error) return <ErrorState message={error} onRetry={() => void loadList()} />;
  if (incidents.length === 0) {
    return <EmptyState title="No incidents found" detail="Correlate scored events in Phase 8 and seed the DB." />;
  }

  const toneForStatus = (s: Incident["status"]) =>
    s === "confirmed_malicious" ? "danger" : s === "false_positive" || s === "resolved" ? "ok" : "warn";

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-bold m-0">Incidents &amp; Analyst Feedback</h1>
        <p className="text-sm m-0 mt-1" style={{ color: "var(--text-muted)" }}>
          Correlated event clusters from Phase 8 NetworkX KG with auditable human triage decisions.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5 items-start">
        <ul className="list-none p-0 m-0 space-y-3" aria-label="Candidate incident list">
          {incidents.map((inc) => (
            <li key={inc.incident_id}>
              <button
                type="button"
                className="card w-full text-left cursor-pointer"
                style={{
                  borderColor:
                    detail?.incident_id === inc.incident_id ? "var(--accent)" : "var(--border-color)",
                }}
                onClick={() => void selectIncident(inc.incident_id)}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-xs font-semibold">{inc.incident_id}</span>
                  <StatusBadge tone={toneForStatus(inc.status)}>{inc.status}</StatusBadge>
                </div>
                <p className="text-sm font-semibold mt-2 mb-1">
                  {inc.predicted_classes.join(", ")} ({inc.event_count} events)
                </p>
                <p className="text-xs m-0" style={{ color: "var(--text-muted)" }}>
                  {inc.capture_session} · {inc.rule_id}
                </p>
              </button>
            </li>
          ))}
        </ul>

        {detail ? (
          <div className="card lg:col-span-2 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-lg font-semibold m-0 font-mono">{detail.incident_id}</h2>
              <StatusBadge tone={toneForStatus(detail.status)}>{detail.status}</StatusBadge>
            </div>
            <p className="text-sm m-0">{detail.rationale}</p>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 text-sm">
              <div>
                <h3 className="text-sm font-semibold m-0 mb-1">Hypothesised ATT&amp;CK (Unverified)</h3>
                <p className="text-xs m-0" style={{ color: "var(--text-muted)" }}>
                  {detail.hypothesised_techniques.length > 0
                    ? detail.hypothesised_techniques.join(", ")
                    : "None mapped"}
                </p>
              </div>
              <div>
                <h3 className="text-sm font-semibold m-0 mb-1">Candidate Mitigations</h3>
                <p className="text-xs m-0" style={{ color: "var(--text-muted)" }}>
                  {detail.candidate_mitigations.length > 0
                    ? detail.candidate_mitigations.join(", ")
                    : "None mapped"}
                </p>
              </div>
            </div>

            <hr style={{ borderColor: "var(--border-color)" }} />
            <form onSubmit={handleFeedbackSubmit} className="space-y-3">
              <h3 className="text-sm font-semibold m-0">Record Analyst Decision</h3>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                <div>
                  <label htmlFor="fb-decision" className="block text-xs font-semibold mb-1">
                    Decision
                  </label>
                  <select
                    id="fb-decision"
                    className="field-input"
                    value={decision}
                    onChange={(e) => setDecision(e.target.value as AnalystFeedback["decision"])}
                  >
                    <option value="needs_more_data">Needs More Data</option>
                    <option value="false_positive">False Positive</option>
                    <option value="confirmed_malicious">Confirmed Malicious</option>
                    <option value="resolved">Resolved</option>
                  </select>
                </div>
                <div>
                  <label htmlFor="fb-notes" className="block text-xs font-semibold mb-1">
                    Triage notes
                  </label>
                  <input
                    id="fb-notes"
                    type="text"
                    className="field-input"
                    value={notes}
                    onChange={(e) => setNotes(e.target.value)}
                  />
                </div>
              </div>
              <button type="submit" className="btn-primary">
                Save decision
              </button>
              {feedbackStatus ? (
                <p role="status" aria-live="polite" className="text-xs m-0" style={{ color: "var(--ok)" }}>
                  {feedbackStatus}
                </p>
              ) : null}
            </form>

            {detail.feedback.length > 0 ? (
              <div>
                <h3 className="text-sm font-semibold m-0 mb-2">Audit Feedback History</h3>
                <ul className="list-none p-0 m-0 space-y-2 text-xs">
                  {detail.feedback.map((fb) => (
                    <li
                      key={fb.id}
                      className="rounded-lg p-2"
                      style={{ background: "var(--surface-subtle)" }}
                    >
                      <strong>{fb.decision}</strong> by {fb.analyst ?? "system"} — {fb.notes || "(no note)"}
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}
          </div>
        ) : null}
      </div>
    </div>
  );
}
