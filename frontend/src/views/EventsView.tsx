import { useCallback, useEffect, useState } from "react";
import { api, type SecurityEvent } from "../api";
import { EmptyState, ErrorState, LoadingState, StatusBadge } from "../components/States";

export function EventsView() {
  const [events, setEvents] = useState<SecurityEvent[]>([]);
  const [selected, setSelected] = useState<SecurityEvent | null>(null);
  const [classFilter, setClassFilter] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.events(classFilter ? { predicted_class: classFilter } : undefined);
      setEvents(res.results);
      if (res.results.length > 0 && !selected) {
        const withShap = res.results.find((e) => e.shap_top_features.length > 0) ?? res.results[0];
        setSelected(withShap);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load events.");
    } finally {
      setLoading(false);
    }
  }, [classFilter, selected]);

  useEffect(() => {
    void load();
  }, [classFilter]); // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold m-0">Events &amp; SHAP Explanations</h1>
          <p className="text-sm m-0 mt-1" style={{ color: "var(--text-muted)" }}>
            Inspect flow records alongside uncalibrated ML scores and non-causal SHAP attributions.
          </p>
        </div>
        <div className="w-56">
          <label htmlFor="events-class-filter" className="block text-xs font-semibold mb-1">
            Filter predicted class
          </label>
          <select
            id="events-class-filter"
            className="field-input"
            value={classFilter}
            onChange={(e) => setClassFilter(e.target.value)}
          >
            <option value="">All classes</option>
            <option value="DDoS">DDoS</option>
            <option value="DoS">DoS</option>
            <option value="PortScan">PortScan</option>
            <option value="BruteForce">BruteForce</option>
            <option value="WebAttack">WebAttack</option>
            <option value="Bot">Bot</option>
          </select>
        </div>
      </div>

      {loading ? <LoadingState label="security events" /> : null}
      {error ? <ErrorState message={error} onRetry={() => void load()} /> : null}
      {!loading && !error && events.length === 0 ? (
        <EmptyState title="No matching events" detail="Clear the class filter or seed additional events." />
      ) : null}

      {!loading && !error && events.length > 0 ? (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-5 items-start">
          <div
            tabIndex={0}
            role="region"
            aria-labelledby="events-table-caption"
            className="table-wrapper lg:col-span-2"
          >
            <table className="responsive-table">
              <caption id="events-table-caption" className="visually-hidden">
                Scored network security events
              </caption>
              <thead>
                <tr>
                  <th scope="col">Event ID</th>
                  <th scope="col">Class</th>
                  <th scope="col">Anomaly Score</th>
                  <th scope="col">Port</th>
                  <th scope="col">Action</th>
                </tr>
              </thead>
              <tbody>
                {events.map((ev) => (
                  <tr key={ev.event_id}>
                    <th scope="row" className="font-mono text-xs">{ev.event_id}</th>
                    <td data-label="Class">
                      <StatusBadge tone={ev.is_malicious_pred ? "warn" : "neutral"}>
                        {ev.predicted_class}
                      </StatusBadge>
                    </td>
                    <td data-label="Anomaly Score">
                      {ev.anomaly_score !== null ? ev.anomaly_score.toFixed(4) : "—"}{" "}
                      <span className="text-xs" style={{ color: "var(--text-muted)" }}>
                        ({ev.is_anomalous ? "flagged" : "below thr."})
                      </span>
                    </td>
                    <td data-label="Port">{ev.destination_port ?? "—"}</td>
                    <td data-label="Action">
                      <button
                        type="button"
                        className="btn-secondary text-xs"
                        aria-label={`Inspect event ${ev.event_id}`}
                        onClick={() => setSelected(ev)}
                      >
                        Inspect
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <aside className="card space-y-3" aria-label="Selected event details">
            {selected ? (
              <>
                <h2 className="text-lg font-semibold m-0">Event Detail</h2>
                <p className="font-mono text-xs break-all m-0" style={{ color: "var(--text-muted)" }}>
                  {selected.event_id}
                </p>
                <div className="flex flex-wrap gap-2">
                  <StatusBadge tone={selected.is_malicious_pred ? "warn" : "neutral"}>
                    Pred: {selected.predicted_class}
                  </StatusBadge>
                  <StatusBadge tone={selected.is_anomalous ? "danger" : "neutral"}>
                    Anomaly: {selected.is_anomalous ? "Flagged" : "Not flagged"}
                  </StatusBadge>
                </div>
                <dl className="text-sm grid grid-cols-2 gap-y-2 m-0">
                  <dt style={{ color: "var(--text-muted)" }}>Session</dt>
                  <dd className="m-0 break-all">{selected.capture_session}</dd>
                  <dt style={{ color: "var(--text-muted)" }}>Anomaly Score</dt>
                  <dd className="m-0">{selected.anomaly_score?.toFixed(4) ?? "—"} (uncalibrated)</dd>
                  <dt style={{ color: "var(--text-muted)" }}>Classifier Score</dt>
                  <dd className="m-0">{selected.top_model_score?.toFixed(4) ?? "—"} (uncalibrated)</dd>
                  <dt style={{ color: "var(--text-muted)" }}>Incident</dt>
                  <dd className="m-0 font-mono text-xs">{selected.incident_id ?? "None"}</dd>
                </dl>

                <hr style={{ borderColor: "var(--border-color)" }} />
                <h3 className="text-sm font-semibold m-0">SHAP Feature Attributions</h3>
                <p className="text-xs m-0" style={{ color: "var(--text-muted)" }}>
                  Statistical contribution to this model prediction — <strong>not causality</strong>.
                </p>
                {selected.shap_top_features.length === 0 ? (
                  <p className="text-xs m-0" style={{ color: "var(--text-muted)" }}>
                    No precomputed SHAP vector stored for this sample row. Select{" "}
                    <code>friday_afternoon_ddos:0061691</code> for live TreeExplainer SHAP.
                  </p>
                ) : (
                  <ul className="list-none p-0 m-0 space-y-2">
                    {selected.shap_top_features.map((f) => {
                      const maxMag = Math.max(
                        0.01,
                        ...selected.shap_top_features.map((x) => Math.abs(x.shap_value))
                      );
                      const pct = Math.min(100, (Math.abs(f.shap_value) / maxMag) * 100);
                      return (
                        <li key={f.feature}>
                          <div className="flex justify-between text-xs mb-1">
                            <span className="font-mono">{f.feature}</span>
                            <span>{f.shap_value >= 0 ? "+" : ""}{f.shap_value.toFixed(3)}</span>
                          </div>
                          <div
                            aria-hidden="true"
                            className="h-2 rounded-full overflow-hidden"
                            style={{ background: "var(--surface-subtle)" }}
                          >
                            <div
                              className="h-full rounded-full"
                              style={{
                                width: `${pct}%`,
                                background: f.shap_value >= 0 ? "var(--accent)" : "var(--warn)",
                              }}
                            />
                          </div>
                        </li>
                      );
                    })}
                  </ul>
                )}
              </>
            ) : (
              <p className="text-sm m-0" style={{ color: "var(--text-muted)" }}>
                Select an event row to inspect scores and SHAP features.
              </p>
            )}
          </aside>
        </div>
      ) : null}
    </div>
  );
}
