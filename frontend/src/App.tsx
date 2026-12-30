import { useEffect, useState } from "react";
import { api, getStoredToken, setStoredToken, type AuthUser } from "./api";
import { EventsView } from "./views/EventsView";
import { IncidentsView } from "./views/IncidentsView";
import { IntelSearchView } from "./views/IntelSearchView";
import { LoginView } from "./views/LoginView";
import { ModelRunsView } from "./views/ModelRunsView";
import { OverviewView } from "./views/OverviewView";
import { ReportsView } from "./views/ReportsView";

type TabId = "overview" | "events" | "incidents" | "intel" | "reports" | "models";

const NAV_ITEMS: Array<{ id: TabId; label: string; title: string }> = [
  { id: "overview", label: "Overview", title: "Overview | SECUENCE" },
  { id: "events", label: "Events & SHAP", title: "Events & SHAP | SECUENCE" },
  { id: "incidents", label: "Incidents", title: "Incidents | SECUENCE" },
  { id: "intel", label: "Intel Search", title: "Intel Search | SECUENCE" },
  { id: "reports", label: "Reports", title: "Investigation Reports | SECUENCE" },
  { id: "models", label: "Model Runs", title: "Model Runs | SECUENCE" },
];

export function App() {
  const [user, setUser] = useState<AuthUser | null>(null);
  const [checkingAuth, setCheckingAuth] = useState(true);
  const [activeTab, setActiveTab] = useState<TabId>("overview");

  useEffect(() => {
    const token = getStoredToken();
    if (!token) {
      setCheckingAuth(false);
      return;
    }
    api
      .me()
      .then((u) => setUser(u))
      .catch(() => {
        setStoredToken(null);
        setUser(null);
      })
      .finally(() => setCheckingAuth(false));
  }, []);

  useEffect(() => {
    if (!user) {
      document.title = "Sign In | SECUENCE";
      return;
    }
    const current = NAV_ITEMS.find((n) => n.id === activeTab);
    document.title = current?.title ?? "SECUENCE";
  }, [activeTab, user]);

  function handleLogout() {
    setStoredToken(null);
    setUser(null);
  }

  if (checkingAuth) {
    return (
      <main className="mx-auto max-w-md px-4 py-16 text-sm" role="status" style={{ color: "var(--text-muted)" }}>
        Checking session...
      </main>
    );
  }

  if (!user) {
    return <LoginView onLogin={(u) => setUser(u)} />;
  }

  return (
    <div className="min-h-screen flex flex-col">
      <a href="#main-content" className="skip-link visually-hidden">
        Skip to main content
      </a>

      <header
        style={{
          background: "var(--surface-card)",
          borderBottom: "1px solid var(--border-color)",
        }}
      >
        <div className="mx-auto max-w-7xl px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <span className="font-bold text-lg tracking-tight" style={{ color: "var(--accent)" }}>
              SECUENCE
            </span>
            <span className="text-xs" style={{ color: "var(--text-muted)" }}>
              Defensive Intelligence Console
            </span>
          </div>

          <div className="flex items-center gap-3 text-sm">
            <span style={{ color: "var(--text-muted)" }}>{user.username}</span>
            <button type="button" className="btn-secondary text-xs" onClick={handleLogout}>
              Sign out
            </button>
          </div>
        </div>

        <nav aria-label="Primary" className="mx-auto max-w-7xl px-4 overflow-x-auto">
          <ul className="list-none p-0 m-0 flex gap-1">
            {NAV_ITEMS.map((item) => {
              const isCurrent = item.id === activeTab;
              return (
                <li key={item.id}>
                  <button
                    type="button"
                    aria-current={isCurrent ? "page" : undefined}
                    onClick={() => setActiveTab(item.id)}
                    className="touch-target px-4 py-2 text-sm font-medium bg-transparent border-0 cursor-pointer whitespace-nowrap"
                    style={{
                      color: isCurrent ? "var(--accent)" : "var(--text-muted)",
                      borderBottom: isCurrent ? "3px solid var(--accent)" : "3px solid transparent",
                    }}
                  >
                    {item.label}
                  </button>
                </li>
              );
            })}
          </ul>
        </nav>
      </header>

      <main id="main-content" tabIndex={-1} className="mx-auto max-w-7xl w-full px-4 py-6 flex-1">
        {activeTab === "overview" ? <OverviewView /> : null}
        {activeTab === "events" ? <EventsView /> : null}
        {activeTab === "incidents" ? <IncidentsView /> : null}
        {activeTab === "intel" ? <IntelSearchView /> : null}
        {activeTab === "reports" ? <ReportsView /> : null}
        {activeTab === "models" ? <ModelRunsView /> : null}
      </main>

      <footer
        className="mx-auto max-w-7xl w-full px-4 py-4 text-xs"
        style={{ color: "var(--text-muted)", borderTop: "1px solid var(--border-color)" }}
      >
        SECUENCE — Defensive-only cybersecurity learning platform. Model scores are uncalibrated; SHAP is non-causal; analyst verification required.
      </footer>
    </div>
  );
}
export default App;
