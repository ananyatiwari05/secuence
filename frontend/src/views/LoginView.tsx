import { useState, type FormEvent } from "react";
import { api, setStoredToken, type AuthUser } from "../api";

export function LoginView({ onLogin }: { onLogin: (user: AuthUser) => void }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  async function handleSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    setError(null);
    if (!username.trim() || !password) {
      setError("Enter both your username and password.");
      return;
    }
    setSubmitting(true);
    try {
      const res = await api.login(username.trim(), password);
      setStoredToken(res.token);
      onLogin({ username: res.username, is_staff: res.is_staff });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Authentication failed.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <main className="mx-auto max-w-md px-4 py-16">
      <div className="card">
        <h1 className="text-2xl font-bold m-0">Sign in to SECUENCE</h1>
        <p className="text-sm mt-2 mb-6" style={{ color: "var(--text-muted)" }}>
          Defensive cybersecurity intelligence &amp; investigation console. Authenticate with your local Django analyst account.
        </p>

        {error ? (
          <div
            role="alert"
            className="mb-4 rounded-lg p-3 text-sm"
            style={{ border: "1px solid var(--danger)", color: "var(--danger)" }}
          >
            {error}
          </div>
        ) : null}

        <form onSubmit={handleSubmit} noValidate>
          <div className="mb-4">
            <label htmlFor="login-username" className="block text-sm font-semibold mb-1">
              Username <span aria-hidden="true">*</span>
            </label>
            <input
              id="login-username"
              name="username"
              type="text"
              className="field-input"
              autoComplete="username"
              autoCorrect="off"
              autoCapitalize="none"
              spellCheck={false}
              required
              aria-invalid={error && !username.trim() ? "true" : undefined}
              value={username}
              onChange={(e) => {
                setUsername(e.target.value);
                if (error) setError(null);
              }}
            />
          </div>

          <div className="mb-5">
            <div className="flex items-center justify-between mb-1">
              <label htmlFor="login-password" className="text-sm font-semibold">
                Password <span aria-hidden="true">*</span>
              </label>
              <button
                type="button"
                className="text-xs underline touch-target px-2 bg-transparent border-0 cursor-pointer"
                style={{ color: "var(--accent)" }}
                aria-pressed={showPassword}
                onClick={() => setShowPassword((v) => !v)}
              >
                {showPassword ? "Hide password" : "Show password"}
              </button>
            </div>
            <input
              id="login-password"
              name="password"
              type={showPassword ? "text" : "password"}
              className="field-input"
              autoComplete="current-password"
              required
              aria-invalid={error && !password ? "true" : undefined}
              value={password}
              onChange={(e) => {
                setPassword(e.target.value);
                if (error) setError(null);
              }}
            />
          </div>

          <button type="submit" className="btn-primary w-full" disabled={submitting}>
            {submitting ? "Signing in..." : "Sign in"}
          </button>
        </form>

        <p className="text-xs mt-5 mb-0" style={{ color: "var(--text-muted)" }}>
          No account yet? Run <code>python3 backend/manage.py createsuperuser</code> locally. Credentials are never hardcoded.
        </p>
      </div>
    </main>
  );
}
