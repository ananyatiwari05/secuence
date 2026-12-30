import { useCallback, useEffect, useState } from "react";
import { api, type OverviewMetrics } from "../api";
import { EmptyState, ErrorState, LoadingState, StatusBadge } from "../components/States";

export function OverviewView() {
  const [data, setData] = useState<OverviewMetrics | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setData(await api.overview());
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load overview.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  if (loading) return <LoadingState label="overview metrics" />;
  if (error) return <ErrorState message={error} onRetry={() => void load()} />;
  if (!data) return <EmptyState title="No metrics" detail="Backend returned an empty response." />;

  const kpis = [
    { label: "Seeded Events", value: data.events_total },
    { label: "Anomalous Flagged", value: data.anomalous_events },
    { label: "Correlated Incidents", value: data.incidents_total },
    { label: "Intel Documents", value: data.intel_documents_total },
    { label: "Investigation Reports", value: data.reports_total },
    { label: "Model Runs Recorded", value: data.model_runs_total },
  ];

  const classEntries = Object.entries(data.predicted_class_counts).sort((a, b) => b[1] - a[1]);
  const maxCount = Math.max(1, ...classEntries.map(([, c]) => c));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-2xl font-bold m-0">Security Overview</h1>
          <p className="text-sm m-0 mt-1" style={{ color: "var(--text-muted)" }}>
            Live database aggregates from Phases 2–10 — zero fabricated dashboard numbers.
          </p>
        </div>
        <StatusBadge tone="neutral">Source: {data.metrics_source}</StatusBadge>
      </div>

      <div className="grid grid-cols-2 md:grid-cols-3 gap-4">
        {kpis.map((item) => (
          <div key={item.label} className="card">
            <p className="text-xs font-semibold uppercase tracking-wide m-0" style={{ color: "var(--text-muted)" }}>
              {item.label}
            </p>
            <p className="text-3xl font-bold mt-2 mb-0">{item.value}</p>
          </div>
        ))}
      </div>

      <div className="card">
        <h2 className="text-lg font-semibold m-0 mb-3">Predicted Threat-Family Distribution</h2>
        {classEntries.length === 0 ? (
          <p className="text-sm m-0" style={{ color: "var(--text-muted)" }}>
            No scored events stored yet. Run <code>seed_real_data</code>.
          </p>
        ) : (
          <div className="space-y-3">
            {classEntries.map(([cls, count]) => (
              <div key={cls}>
                <div className="flex justify-between text-sm mb-1">
                  <span className="font-medium">{cls}</span>
                  <span>{count}</span>
                </div>
                <div
                  aria-hidden="true"
                  className="h-3 rounded-full overflow-hidden"
                  style={{ background: "var(--surface-subtle)" }}
                >
                  <div
                    className="h-full rounded-full"
                    style={{
                      width: `${(count / maxCount) * 100}%`,
                      background: "var(--accent)",
                    }}
                  />
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="card text-sm" style={{ borderColor: "var(--warn)" }}>
        <p className="font-semibold m-0" style={{ color: "var(--warn)" }}>
          Epistemic Notice — Analyst Review Remains Central
        </p>
        <p className="mt-1 mb-0" style={{ color: "var(--text-muted)" }}>
          Anomaly scores and classifier confidences shown in SECUENCE are <strong>uncalibrated</strong> outputs from lab benchmarks (CIC-IDS2017). SHAP values reflect statistical association, not causality. No event is marked a confirmed attack automatically.
        </p>
      </div>
    </div>
  );
}
