import type { ReactNode } from "react";

export function LoadingState({ label }: { label: string }) {
  return (
    <div role="status" aria-live="polite" className="card text-sm" style={{ color: "var(--text-muted)" }}>
      Loading {label}...
    </div>
  );
}

export function ErrorState({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div
      role="alert"
      className="card"
      style={{ borderColor: "var(--danger)", color: "var(--danger)" }}
    >
      <p className="font-semibold m-0">Unable to load data</p>
      <p className="text-sm mt-1 mb-0">{message}</p>
      {onRetry ? (
        <button type="button" className="btn-secondary mt-3" onClick={onRetry}>
          Retry request
        </button>
      ) : null}
    </div>
  );
}

export function EmptyState({ title, detail }: { title: string; detail: string }) {
  return (
    <div className="card text-sm">
      <p className="font-semibold m-0">{title}</p>
      <p className="mt-1 mb-0" style={{ color: "var(--text-muted)" }}>
        {detail}
      </p>
    </div>
  );
}

export function StatusBadge({
  tone,
  children,
}: {
  tone: "neutral" | "warn" | "danger" | "ok";
  children: ReactNode;
}) {
  const colorVar =
    tone === "danger"
      ? "var(--danger)"
      : tone === "warn"
        ? "var(--warn)"
        : tone === "ok"
          ? "var(--ok)"
          : "var(--text-muted)";
  return (
    <span
      style={{
        border: `1px solid ${colorVar}`,
        color: colorVar,
        padding: "0.15rem 0.55rem",
        borderRadius: "999px",
        fontSize: "0.78rem",
        fontWeight: 600,
        display: "inline-block",
        whiteSpace: "nowrap",
      }}
    >
      {children}
    </span>
  );
}
