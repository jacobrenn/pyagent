import { useEffect, useState } from "preact/hooks";
import { api, ApiError, onUnauthorized, setServerApiKey } from "./api/client";
import { AgentsPage } from "./pages/AgentsPage";
import { ChatPage } from "./pages/ChatPage";
import { McpPage } from "./pages/McpPage";
import { ProfilesPage } from "./pages/ProfilesPage";
import { ResourcesPage } from "./pages/ResourcesPage";
import type {
  AgentDefinition,
  AgentsResponse,
  ProfilesResponse,
  RuntimeInfo,
} from "./types";

type Page = "chat" | "profiles" | "resources" | "agents" | "mcp";
type AuthState = "checking" | "required" | "ready";

function AuthGate({
  busy,
  error,
  onSubmit,
}: {
  busy: boolean;
  error: string;
  onSubmit: (key: string) => void;
}) {
  const [key, setKey] = useState("");
  return (
    <main className="auth-gate">
      <form
        className="auth-card"
        onSubmit={(event) => {
          event.preventDefault();
          if (key) onSubmit(key);
        }}
      >
        <div className="brand__mark" aria-hidden="true">P</div>
        <span className="auth-card__eyebrow">Server authentication</span>
        <h1>Enter API key</h1>
        <p>
          This PyAgent server requires its configured API key before it will
          provide profiles, conversations, tools, or saved checkpoints.
        </p>
        <label htmlFor="server-api-key">API key</label>
        <input
          id="server-api-key"
          type="password"
          value={key}
          autoComplete="off"
          autoFocus
          onInput={(event) => setKey(event.currentTarget.value)}
        />
        {error && <div className="form-message form-message--error" role="alert">{error}</div>}
        <button className="primary-button" type="submit" disabled={busy || !key}>
          {busy ? "Checking…" : "Unlock"}
        </button>
        <small>Held in memory only. Reloading this page clears it.</small>
      </form>
    </main>
  );
}

function pageFromHash(): Page {
  const route = window.location.hash.split("?", 1)[0];
  if (route === "#/profiles") return "profiles";
  if (route === "#/resources") return "resources";
  if (route === "#/agents") return "agents";
  if (route === "#/mcp") return "mcp";
  return "chat";
}

export function App() {
  const [page, setPage] = useState<Page>(pageFromHash());
  const [profiles, setProfiles] = useState<ProfilesResponse | null>(null);
  const [profilesLoading, setProfilesLoading] = useState(true);
  const [profilesError, setProfilesError] = useState("");
  const [agents, setAgents] = useState<AgentsResponse | null>(null);
  const [agentsLoading, setAgentsLoading] = useState(true);
  const [agentsError, setAgentsError] = useState("");
  const [agentLaunch, setAgentLaunch] = useState<{
    name: string;
    revision: number;
    nonce: number;
  } | null>(null);
  const [runtime, setRuntime] = useState<RuntimeInfo>({
    health: "loading",
    version: "…",
  });
  const [authState, setAuthState] = useState<AuthState>("checking");
  const [authBusy, setAuthBusy] = useState(false);
  const [authError, setAuthError] = useState("");

  const refreshProfiles = async () => {
    setProfilesLoading(true);
    try {
      setProfiles(await api.listProfiles());
      setProfilesError("");
    } catch (error) {
      setProfilesError(
        error instanceof Error ? error.message : "Could not load profiles.",
      );
    } finally {
      setProfilesLoading(false);
    }
  };

  const refreshAgents = async () => {
    setAgentsLoading(true);
    try {
      setAgents(await api.listAgents());
      setAgentsError("");
    } catch (error) {
      setAgentsError(
        error instanceof Error ? error.message : "Could not load agents.",
      );
    } finally {
      setAgentsLoading(false);
    }
  };

  const refreshRuntime = async () => {
    const [health, version] = await Promise.all([api.health(), api.version()]);
    setRuntime({
      health: health.status === "ok" ? "online" : "offline",
      version: version.version,
    });
  };

  const loadConfiguration = () =>
    Promise.all([refreshProfiles(), refreshAgents()]);

  useEffect(() => {
    let cancelled = false;
    const handleHash = () => setPage(pageFromHash());
    window.addEventListener("hashchange", handleHash);
    const unsubscribe = onUnauthorized(() => {
      setServerApiKey(null);
      setAuthError("");
      setAuthBusy(false);
      setAuthState("required");
    });
    const bootstrap = async () => {
      try {
        await refreshRuntime();
        if (cancelled) return;
        setAuthState("ready");
        void loadConfiguration();
      } catch (error) {
        if (cancelled) return;
        if (error instanceof ApiError && error.status === 401) {
          setAuthState("required");
          return;
        }
        // Keep the existing offline behavior for non-auth failures: render
        // the workspace and surface configuration errors in the normal UI.
        setRuntime({ health: "offline", version: "unknown" });
        setAuthState("ready");
        void loadConfiguration();
      }
    };
    void bootstrap();
    return () => {
      cancelled = true;
      unsubscribe();
      window.removeEventListener("hashchange", handleHash);
    };
  }, []);

  const unlock = async (key: string) => {
    setAuthBusy(true);
    setAuthError("");
    setServerApiKey(key);
    try {
      await refreshRuntime();
      setAuthState("ready");
      void loadConfiguration();
    } catch (error) {
      setServerApiKey(null);
      if (error instanceof ApiError && error.status === 401) {
        setAuthError("Invalid API key.");
      } else {
        setAuthError(
          error instanceof Error ? error.message : "Could not reach the server.",
        );
      }
      setAuthState("required");
    } finally {
      setAuthBusy(false);
    }
  };

  const navigate = (nextPage: Page) => {
    window.location.hash = `#/${nextPage}`;
    setPage(nextPage);
  };

  const runAgent = (agent: AgentDefinition) => {
    setAgentLaunch({
      name: agent.name,
      revision: agent.revision,
      nonce: Date.now(),
    });
    navigate("chat");
  };

  if (authState === "checking") {
    return <main className="auth-gate"><div className="page-loading">Connecting to PyAgent…</div></main>;
  }
  if (authState === "required") {
    return <AuthGate busy={authBusy} error={authError} onSubmit={(key) => void unlock(key)} />;
  }

  return (
    <div class="app-shell">
      <header class="app-header">
        <button class="brand" onClick={() => navigate("chat")}>
          <span class="brand__mark">P</span>
          <span>
            <strong>PyAgent</strong>
            <small>coding workspace</small>
          </span>
        </button>
        <nav aria-label="Primary navigation">
          <button
            class={page === "chat" ? "is-active" : ""}
            onClick={() => navigate("chat")}
          >
            Chat
          </button>
          <button
            class={page === "agents" ? "is-active" : ""}
            onClick={() => navigate("agents")}
          >
            Agents
          </button>
          <button
            class={page === "resources" ? "is-active" : ""}
            onClick={() => navigate("resources")}
          >
            Resources
          </button>
          <button
            class={page === "mcp" ? "is-active" : ""}
            onClick={() => navigate("mcp")}
          >
            MCP
          </button>
          <button
            class={page === "profiles" ? "is-active" : ""}
            onClick={() => navigate("profiles")}
          >
            Profiles
          </button>
          <a href="/docs" target="_blank" rel="noreferrer">API</a>
        </nav>
        <div class="runtime-pill" title={`PyAgent ${runtime.version}`}>
          <i class={`runtime-pill__dot runtime-pill__dot--${runtime.health}`} />
          <span>{runtime.health === "online" ? "Server online" : runtime.health}</span>
          <small>v{runtime.version}</small>
        </div>
      </header>

      {(profilesError || agentsError) && (
        <div class="global-error">
          <span>Some server configuration could not be loaded.</span>
          <code>{profilesError || agentsError}</code>
          <button onClick={() => void Promise.all([refreshProfiles(), refreshAgents()])}>Retry</button>
        </div>
      )}

      <main class="app-main">
        {page === "chat" && (
          <ChatPage
            profiles={profiles}
            agents={agents}
            agentLaunch={agentLaunch}
            onAgentLaunchHandled={() => setAgentLaunch(null)}
            onOpenProfiles={() => navigate("profiles")}
          />
        )}
        {page === "agents" && (
          <AgentsPage
            agents={agents}
            profiles={profiles}
            loading={agentsLoading}
            onRefresh={refreshAgents}
            onRun={runAgent}
          />
        )}
        {page === "resources" && <ResourcesPage />}
        {page === "mcp" && <McpPage />}
        {page === "profiles" && (
          <ProfilesPage
            profiles={profiles}
            loading={profilesLoading}
            onRefresh={refreshProfiles}
          />
        )}
      </main>
    </div>
  );
}
