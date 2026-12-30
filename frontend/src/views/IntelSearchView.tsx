import { useCallback, useEffect, useState, type FormEvent } from "react";
import { api, type IntelSearchResponse } from "../api";
import { EmptyState, ErrorState, LoadingState, StatusBadge } from "../components/States";

export function IntelSearchView() {
  const [query, setQuery] = useState("");
  const [docType, setDocType] = useState("");
  const [data, setData] = useState<IntelSearchResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const runSearch = useCallback(async (q: string, dt: string) => {
    setLoading(true);
    setError(null);
    try {
      setData(await api.intelSearch(q, dt));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Search failed.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void runSearch("", "");
  }, [runSearch]);

  function handleSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    void runSearch(query, docType);
  }

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-2xl font-bold m-0">Threat Intelligence Search</h1>
        <p className="text-sm m-0 mt-1" style={{ color: "var(--text-muted)" }}>
          ID-preserving BM25 search over indexed CISA KEV, MITRE ATT&amp;CK, and NVD chunks. Exact IDs like <code>CVE-2026-156442</code> or <code>T1498.001</code> match directly.
        </p>
      </div>

      <search>
        <form onSubmit={handleSubmit} className="card grid grid-cols-1 md:grid-cols-4 gap-3 items-end">
          <div className="md:col-span-2">
            <label htmlFor="intel-q" className="block text-xs font-semibold mb-1">
              Query or exact ID
            </label>
            <input
              id="intel-q"
              type="search"
              className="field-input"
              autoCorrect="off"
              autoCapitalize="none"
              spellCheck={false}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </div>
          <div>
            <label htmlFor="intel-type" className="block text-xs font-semibold mb-1">
              Document type
            </label>
            <select
              id="intel-type"
              className="field-input"
              value={docType}
              onChange={(e) => setDocType(e.target.value)}
            >
              <option value="">All types</option>
              <option value="kev_advisory">CISA KEV Advisory</option>
              <option value="attack_technique">ATT&amp;CK Technique</option>
              <option value="attack_mitigation">ATT&amp;CK Mitigation</option>
              <option value="cve_record">NVD CVE Record</option>
            </select>
          </div>
          <button type="submit" className="btn-primary">
            Search intel
          </button>
        </form>
      </search>

      {loading ? <LoadingState label="threat intelligence" /> : null}
      {error ? <ErrorState message={error} onRetry={() => void runSearch(query, docType)} /> : null}
      {!loading && !error && data && data.results.length === 0 ? (
        <EmptyState
          title="No matching intelligence found"
          detail="Try a broader term, exact CVE/ATT&CK ID, or remove the document-type filter."
        />
      ) : null}

      {!loading && !error && data && data.results.length > 0 ? (
        <div className="space-y-3">
          <div className="flex flex-wrap gap-2 text-xs" style={{ color: "var(--text-muted)" }}>
            <StatusBadge tone="neutral">Mode: {data.mode}</StatusBadge>
            <StatusBadge tone="neutral">Latency: {data.latency_ms.toFixed(2)} ms</StatusBadge>
            <StatusBadge tone="neutral">Results: {data.results.length}</StatusBadge>
          </div>

          <ul className="list-none p-0 m-0 space-y-3">
            {data.results.map((item, i) => (
              <li key={item.chunk_id ?? item.document_id ?? `${i}`} className="card">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 className="text-base font-semibold m-0">{item.title}</h2>
                  <StatusBadge tone="neutral">{item.doc_type}</StatusBadge>
                </div>
                <p className="text-sm mt-2 mb-2">{item.text ?? item.excerpt}</p>
                <p className="text-xs m-0" style={{ color: "var(--text-muted)" }}>
                  Source: {item.source_name}
                  {typeof item.score === "number" ? ` · Score: ${item.score.toFixed(3)}` : ""} ·{" "}
                  <a
                    href={item.source_url}
                    target="_blank"
                    rel="noreferrer"
                    style={{ color: "var(--accent)" }}
                  >
                    Open authoritative source
                  </a>
                </p>
              </li>
            ))}
          </ul>
        </div>
      ) : null}
    </div>
  );
}
