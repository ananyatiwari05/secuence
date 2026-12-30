import { useCallback, useEffect, useState, type FormEvent } from "react";
import { api, type Incident, type InvestigationReportRecord } from "../api";
import { EmptyState, ErrorState, LoadingState, StatusBadge } from "../components/States";

export function ReportsView() {
  const [reports, setReports] = useState<InvestigationReportRecord[]>([]);
  const [incidents, setIncidents] = useState<Incident[]>([]);
  const [selected, setSelected] = useState<InvestigationReportRecord | null>(null);
  const [question, setQuestion] = useState("");
  const [incidentId, setIncidentId] = useState("");
  const [generating, setGenerating] = useState(false);
  const [genError, setGenError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const [repRes, incRes] = await Promise.all([api.reports(), api.incidents()]);
      setReports(repRes.results);
      setIncidents(incRes.results);
      if (repRes.results.length > 0 && !selected) {
        setSelected(repRes.results[0]);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load investigation reports.");
    } finally {
      setLoading(false);
    }
  }, [selected]);

  useEffect(() => {
    void load();
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  async function handleGenerate(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setGenError(null);
    if (question.trim().length < 3) {
      setGenError("Enter an analyst question of at least 3 characters.");
      return;
    }
    setGenerating(true);
    try {
      const created = await api.generateReport({
        question: question.trim(),
        incident_id: incidentId || undefined,
        top_k: 5,
      });
      setReports((prev) => [created, ...prev]);
      setSelected(created);
      setQuestion("");
    } catch (err) {
      setGenError(err instanceof Error ? err.message : "Report generation failed.");
    } finally {
      setGenerating(false);
    }
  }

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-bold m-0">Investigation Reports</h1>
        <p className="text-sm m-0 mt-1" style={{ color: "var(--text-muted)" }}>
          Evidence-grounded reports separating observations, model outputs, retrieved facts, hypotheses, and abstentions.
        </p>
      </div>

      <form onSubmit={handleGenerate} className="card space-y-3" noValidate>
        <h2 className="text-base font-semibold m-0">Generate New Grounded Report</h2>
        <div className="grid grid-cols-1 md:grid-cols-4 gap-3 items-end">
          <div className="md:col-span-2">
            <label htmlFor="rep-question" className="block text-xs font-semibold mb-1">
              Analyst question <span aria-hidden="true">*</span>
            </label>
            <input
              id="rep-question"
              type="text"
              className="field-input"
              required
              minLength={3}
              aria-invalid={genError ? "true" : undefined}
              value={question}
              onChange={(e) => {
                setQuestion(e.target.value);
                if (genError) setGenError(null);
              }}
            />
          </div>
          <div>
            <label htmlFor="rep-incident" className="block text-xs font-semibold mb-1">
              Attach incident (optional)
            </label>
            <select
              id="rep-incident"
              className="field-input"
              value={incidentId}
              onChange={(e) => setIncidentId(e.target.value)}
            >
              <option value="">None (intel lookup only)</option>
              {incidents.map((inc) => (
                <option key={inc.incident_id} value={inc.incident_id}>
                  {inc.incident_id} ({inc.predicted_classes.join("/")})
                </option>
              ))}
            </select>
          </div>
          <button type="submit" className="btn-primary" disabled={generating}>
            {generating ? "Generating..." : "Generate report"}
          </button>
        </div>
        {genError ? (
          <p role="alert" className="text-xs m-0" style={{ color: "var(--danger)" }}>
            {genError}
          </p>
        ) : null}
      </form>

      {loading ? <LoadingState label="investigation reports" /> : null}
      {error ? <ErrorState message={error} onRetry={() => void load()} /> : null}
      {!loading && !error && reports.length === 0 ? (
        <EmptyState title="No reports yet" detail="Generate a grounded report above." />
      ) : null}

      {!loading && !error && reports.length > 0 ? (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-5 items-start">
          <ul className="list-none p-0 m-0 space-y-3" aria-label="Saved investigation reports">
            {reports.map((rep) => (
              <li key={rep.investigation_id}>
                <button
                  type="button"
                  className="card w-full text-left cursor-pointer"
                  style={{
                    borderColor:
                      selected?.investigation_id === rep.investigation_id
                        ? "var(--accent)"
                        : "var(--border-color)",
                  }}
                  onClick={() => setSelected(rep)}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-xs font-semibold">{rep.investigation_id}</span>
                    <StatusBadge tone={rep.insufficient_evidence ? "danger" : "ok"}>
                      {rep.insufficient_evidence ? "Insufficient evidence" : "Grounded"}
                    </StatusBadge>
                  </div>
                  <p className="text-xs mt-2 mb-0 line-clamp-2" style={{ color: "var(--text-muted)" }}>
                    {rep.summary}
                  </p>
                </button>
              </li>
            ))}
          </ul>

          {selected ? (
            <article className="card lg:col-span-2 space-y-4">
              <div className="flex flex-wrap items-center gap-2">
                <h2 className="text-lg font-semibold m-0 font-mono">{selected.investigation_id}</h2>
                <StatusBadge tone={selected.insufficient_evidence ? "danger" : "ok"}>
                  {selected.insufficient_evidence ? "Insufficient evidence" : "Evidence-grounded"}
                </StatusBadge>
                <StatusBadge tone="neutral">Confirmed attack: {String(selected.confirmed_attack)}</StatusBadge>
                <StatusBadge tone="neutral">LLM generated: {String(selected.is_llm_generated)}</StatusBadge>
              </div>

              <p className="text-sm m-0">{selected.summary}</p>
              <p className="text-xs font-mono m-0" style={{ color: "var(--text-muted)" }}>
                Generator: {selected.generator_mode} · Context hash: {selected.context_hash}
              </p>

              {selected.report_payload.prompt_injection_warnings?.length > 0 ? (
                <div
                  role="alert"
                  className="rounded-lg p-3 text-xs"
                  style={{ border: "1px solid var(--danger)", color: "var(--danger)" }}
                >
                  <strong>Prompt-injection warning:</strong>{" "}
                  {selected.report_payload.prompt_injection_warnings
                    .map((w) => `${w.pattern} in ${w.source_id}`)
                    .join("; ")}
                </div>
              ) : null}

              {selected.report_payload.observations?.length > 0 ? (
                <section>
                  <h3 className="text-sm font-semibold m-0 mb-1">Observations</h3>
                  <ul className="text-sm pl-5 m-0">
                    {selected.report_payload.observations.map((o, i) => (
                      <li key={i}>{o}</li>
                    ))}
                  </ul>
                </section>
              ) : null}

              {selected.report_payload.model_predictions?.length > 0 ? (
                <section>
                  <h3 className="text-sm font-semibold m-0 mb-1">Model Predictions (Uncalibrated)</h3>
                  <ul className="text-sm pl-5 m-0">
                    {selected.report_payload.model_predictions.map((m, i) => (
                      <li key={i}>{m}</li>
                    ))}
                  </ul>
                </section>
              ) : null}

              {selected.report_payload.retrieved_facts?.length > 0 ? (
                <section>
                  <h3 className="text-sm font-semibold m-0 mb-1">Retrieved Facts</h3>
                  <ul className="list-none p-0 m-0 space-y-2 text-xs">
                    {selected.report_payload.retrieved_facts.map((f) => (
                      <li key={f.source_id} className="rounded-lg p-2" style={{ background: "var(--surface-subtle)" }}>
                        <strong>{f.title}</strong> ({f.source_name}) — {f.fact_excerpt}{" "}
                        <a href={f.source_url} target="_blank" rel="noreferrer" style={{ color: "var(--accent)" }}>
                          Source
                        </a>
                      </li>
                    ))}
                  </ul>
                </section>
              ) : null}

              {selected.report_payload.hypotheses?.length > 0 ? (
                <section>
                  <h3 className="text-sm font-semibold m-0 mb-1">Hypotheses (Unverified)</h3>
                  <ul className="text-sm pl-5 m-0">
                    {selected.report_payload.hypotheses.map((h, i) => (
                      <li key={i}>{h}</li>
                    ))}
                  </ul>
                </section>
              ) : null}

              <section>
                <h3 className="text-sm font-semibold m-0 mb-1">Recommended Defensive Next Steps</h3>
                <ul className="text-sm pl-5 m-0">
                  {selected.report_payload.recommended_defensive_steps.map((s, i) => (
                    <li key={i}>{s}</li>
                  ))}
                </ul>
              </section>

              <section>
                <h3 className="text-sm font-semibold m-0 mb-1">Missing Evidence</h3>
                <ul className="text-sm pl-5 m-0" style={{ color: "var(--text-muted)" }}>
                  {selected.report_payload.missing_evidence.map((m, i) => (
                    <li key={i}>{m}</li>
                  ))}
                </ul>
              </section>

              <section>
                <h3 className="text-sm font-semibold m-0 mb-1">
                  Resolved Citations ({Object.keys(selected.report_payload.resolved_citations || {}).length})
                </h3>
                <ul className="list-none p-0 m-0 text-xs space-y-1 font-mono" style={{ color: "var(--text-muted)" }}>
                  {Object.entries(selected.report_payload.resolved_citations || {}).map(([id, origin]) => (
                    <li key={id}>
                      {id} → {origin}
                    </li>
                  ))}
                </ul>
              </section>
            </article>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}
