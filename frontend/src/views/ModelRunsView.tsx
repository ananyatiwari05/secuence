import { useCallback, useEffect, useState } from "react";
import { api, type ModelRun } from "../api";
import { EmptyState, ErrorState, LoadingState, StatusBadge } from "../components/States";

export function ModelRunsView() {
  const [runs, setRuns] = useState<ModelRun[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.modelRuns();
      setRuns(res.results);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load model runs.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  if (loading) return <LoadingState label="model runs" />;
  if (error) return <ErrorState message={error} onRetry={() => void load()} />;
  if (runs.length === 0) return <EmptyState title="No model runs" detail="Run seed_real_data to populate Phase 2 & 3 benchmarks." />;

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-bold m-0">Model Benchmarks &amp; Runs</h1>
        <p className="text-sm m-0 mt-1" style={{ color: "var(--text-muted)" }}>
          Measured Phase 2 anomaly &amp; Phase 3 supervised metrics loaded from PostgreSQL/SQLite.
        </p>
      </div>

      <div tabIndex={0} role="region" aria-labelledby="runs-caption" className="table-wrapper">
        <table className="responsive-table">
          <caption id="runs-caption" className="visually-hidden">
            Versioned ML model benchmark runs
          </caption>
          <thead>
            <tr>
              <th scope="col">Model</th>
              <th scope="col">Phase</th>
              <th scope="col">Dataset</th>
              <th scope="col">Key Metrics</th>
              <th scope="col">Calibrated?</th>
            </tr>
          </thead>
          <tbody>
            {runs.map((r) => {
              const m = r.metrics_json;
              const summary =
                typeof m.macro_f1 === "number"
                  ? `macro-F1 ${m.macro_f1.toFixed(4)} · weighted-F1 ${Number(m.weighted_f1 ?? 0).toFixed(4)}`
                  : `F1 ${Number(m.f1 ?? 0).toFixed(4)} · ROC-AUC ${Number(m.roc_auc ?? 0).toFixed(4)} · PR-AUC ${Number(m.pr_auc ?? 0).toFixed(4)}`;
              return (
                <tr key={r.run_id}>
                  <th scope="row" className="font-mono text-xs">{r.model_name}</th>
                  <td data-label="Phase">{r.phase}</td>
                  <td data-label="Dataset">{r.dataset_name}</td>
                  <td data-label="Key Metrics" className="font-mono text-xs">{summary}</td>
                  <td data-label="Calibrated?">
                    <StatusBadge tone="neutral">{r.is_calibrated ? "Yes" : "No"}</StatusBadge>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
