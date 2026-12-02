import { useEffect, useMemo, useState } from "preact/hooks";
import { api } from "../api/client";
import {
  KeyValueEditor,
  type KeyValueRow,
  rowsFromRecord,
  rowsToRecord,
} from "../components/KeyValueEditor";
import type {
  McpListResponse,
  McpServerEntry,
  McpTestResponse,
} from "../types";

type Transport = "stdio" | "http";

interface McpDraft {
  name: string;
  transport: Transport;
  command: string;
  args: string[];
  env: KeyValueRow[];
  cwd: string;
  url: string;
  headers: KeyValueRow[];
  enabled: boolean;
}

function blankDraft(): McpDraft {
  return {
    name: "",
    transport: "stdio",
    command: "",
    args: [],
    env: [],
    cwd: "",
    url: "",
    headers: [],
    enabled: true,
  };
}

function draftForServer(server: McpServerEntry): McpDraft {
  return {
    name: server.name,
    transport: server.transport === "http" ? "http" : "stdio",
    command: server.command ?? "",
    args: [...server.args],
    env: rowsFromRecord(server.env, "string"),
    cwd: server.cwd ?? "",
    url: server.url ?? "",
    headers: rowsFromRecord(server.headers, "string"),
    enabled: server.enabled,
  };
}

function buildPayload(
  draft: McpDraft,
  creating: boolean,
): Record<string, unknown> {
  const payload: Record<string, unknown> = { enabled: draft.enabled };
  if (draft.transport === "stdio") {
    const command = draft.command.trim();
    if (!command) throw new Error("Enter the command for the stdio server.");
    payload.command = command;
    payload.args = draft.args;
    payload.env = rowsToRecord(draft.env, "Environment variables", "string");
    const cwd = draft.cwd.trim();
    if (cwd) payload.cwd = cwd;
    else if (!creating) payload.cwd = null;
    if (!creating) {
      // Clear HTTP-only fields so switching transports is unambiguous.
      payload.url = null;
      payload.headers = null;
    }
  } else {
    const url = draft.url.trim();
    if (!url) throw new Error("Enter the URL for the HTTP server.");
    if (!/^https?:\/\//i.test(url)) {
      throw new Error("The server URL must start with http:// or https://.");
    }
    payload.url = url;
    payload.headers = rowsToRecord(draft.headers, "HTTP headers", "string");
    if (!creating) {
      // Clear stdio-only fields so switching transports is unambiguous.
      payload.command = null;
      payload.args = null;
      payload.env = null;
      payload.cwd = null;
    }
  }
  return payload;
}

function StatusBadge({ state }: { state: string }) {
  return <span class={`status-badge status-badge--${state}`}>{state}</span>;
}

function serverStatus(server: McpServerEntry): string {
  return server.enabled ? server.status : "disabled";
}

export function McpPage() {
  const [inventory, setInventory] = useState<McpListResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [selectedName, setSelectedName] = useState("");
  const [creating, setCreating] = useState(false);
  const [draft, setDraft] = useState<McpDraft>(blankDraft());
  const [busy, setBusy] = useState("");
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const [testResult, setTestResult] = useState<McpTestResponse | null>(null);

  const servers = useMemo(() => inventory?.servers ?? [], [inventory]);
  const selected = useMemo(
    () => servers.find((server) => server.name === selectedName) ?? null,
    [servers, selectedName],
  );

  const loadInventory = async () => {
    setLoading(true);
    try {
      setInventory(await api.listMcpServers());
    } catch (caught) {
      setError(
        caught instanceof Error ? caught.message : "Could not load MCP servers.",
      );
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadInventory();
  }, []);

  useEffect(() => {
    if (creating || loading) return;
    if (!selectedName && servers.length) {
      setSelectedName(servers[0].name);
    }
  }, [servers, creating, loading, selectedName]);

  useEffect(() => {
    if (creating) return;
    setDraft(selected ? draftForServer(selected) : blankDraft());
  }, [selected, creating]);

  const beginCreate = () => {
    setCreating(true);
    setSelectedName("");
    setDraft(blankDraft());
    setTestResult(null);
    setError("");
    setNotice("");
  };

  const chooseServer = (name: string) => {
    setCreating(false);
    setSelectedName(name);
    setTestResult(null);
    setError("");
    setNotice("");
  };

  const save = async () => {
    setError("");
    setNotice("");
    setBusy("save");
    try {
      if (creating) {
        const name = draft.name.trim();
        if (!/^[a-z0-9_-]{1,32}$/.test(name)) {
          throw new Error(
            "Name must be 1-32 characters using lowercase letters, numbers, _ or -.",
          );
        }
        const created = await api.createMcpServer({
          name,
          ...buildPayload(draft, true),
        });
        setCreating(false);
        setSelectedName(created.name);
        await loadInventory();
        setNotice(`Added MCP server “${created.name}”.`);
      } else if (selected) {
        await api.updateMcpServer(
          selected.name,
          buildPayload(draft, false),
        );
        await loadInventory();
        setNotice(`Saved ${selected.name}.`);
      }
    } catch (caught) {
      setError(
        caught instanceof Error ? caught.message : "Could not save MCP server.",
      );
    } finally {
      setBusy("");
    }
  };

  const testConnection = async () => {
    if (!selected) return;
    setBusy("test");
    setError("");
    setTestResult(null);
    try {
      const result = await api.testMcpServer(selected.name);
      setTestResult(result);
      await loadInventory();
    } catch (caught) {
      setError(
        caught instanceof Error ? caught.message : "Could not test MCP server.",
      );
    } finally {
      setBusy("");
    }
  };

  const setEnabled = async (enabled: boolean) => {
    if (!selected) return;
    setBusy("toggle");
    setError("");
    try {
      if (enabled) await api.enableMcpServer(selected.name);
      else await api.disableMcpServer(selected.name);
      await loadInventory();
      setNotice(`${selected.name} ${enabled ? "enabled" : "disabled"}.`);
    } catch (caught) {
      setError(
        caught instanceof Error
          ? caught.message
          : `Could not ${enabled ? "enable" : "disable"} MCP server.`,
      );
    } finally {
      setBusy("");
    }
  };

  const remove = async () => {
    if (!selected || !confirm(`Delete MCP server “${selected.name}”?`)) return;
    setBusy("delete");
    setError("");
    try {
      await api.deleteMcpServer(selected.name);
      const remaining = servers.filter(
        (server) => server.name !== selected.name,
      );
      setSelectedName(remaining[0]?.name ?? "");
      setTestResult(null);
      await loadInventory();
      setNotice(`Removed MCP server “${selected.name}”.`);
    } catch (caught) {
      setError(
        caught instanceof Error ? caught.message : "Could not delete MCP server.",
      );
    } finally {
      setBusy("");
    }
  };

  const updateDraft = <K extends keyof McpDraft>(
    field: K,
    value: McpDraft[K],
  ) => setDraft((current) => ({ ...current, [field]: value }));

  return (
    <div class="profiles-page mcp-page">
      <section class="profiles-hero">
        <div>
          <p class="eyebrow">Model Context Protocol</p>
          <h1>MCP servers</h1>
          <p>Connect local and remote tool servers without editing JSON.</p>
        </div>
        <div class="mcp-hero-actions">
          <button
            class="secondary-button"
            onClick={() => void loadInventory()}
            disabled={loading}
          >
            {loading ? "Refreshing…" : "Refresh"}
          </button>
          <button class="primary-button" onClick={beginCreate}>
            + New server
          </button>
        </div>
      </section>

      {inventory && !inventory.enabled && (
        <div class="env-banner">
          <span>MCP disabled</span>
          <p>
            <code>PYAGENT_MCP_ENABLED</code> is off, so configured servers will
            not be connected or exposed to agents.
          </p>
        </div>
      )}
      {inventory?.error && (
        <div class="mcp-global-warning inventory-warning">
          {inventory.error}
        </div>
      )}

      <div class="profiles-layout">
        <aside class="profile-list-panel">
          <div class="profile-list-panel__header">
            <span>{servers.length} configured</span>
            <button class="text-button" onClick={() => void loadInventory()}>
              Refresh
            </button>
          </div>
          {loading && <div class="mini-loading">Loading MCP servers…</div>}
          {servers.map((server) => (
            <button
              key={server.name}
              class={`profile-list-item${
                selected?.name === server.name && !creating ? " is-active" : ""
              }`}
              onClick={() => chooseServer(server.name)}
            >
              <div>
                <strong>{server.name}</strong>
                <StatusBadge state={serverStatus(server)} />
              </div>
              <span>
                {server.transport === "stdio" ? server.command : server.url}
              </span>
              <small>
                {server.transport} · {server.tool_count}
                {server.tool_count === 1 ? " tool" : " tools"}
              </small>
            </button>
          ))}
          {!loading && !servers.length && (
            <div class="profile-empty">
              <p>No MCP servers configured.</p>
              <button onClick={beginCreate}>Add the first one</button>
            </div>
          )}
        </aside>

        <section class="profile-editor">
          <header class="profile-editor__header">
            <div>
              <p class="eyebrow">
                {creating ? "New connection" : "Server details"}
              </p>
              <h2>
                {creating
                  ? "Add an MCP server"
                  : (selected?.name ?? "Select a server")}
              </h2>
            </div>
            {!creating && selected && (
              <div class="profile-actions">
                <button
                  onClick={() => void testConnection()}
                  disabled={Boolean(busy)}
                >
                  {busy === "test" ? "Testing…" : "Test connection"}
                </button>
                <button
                  onClick={() => void setEnabled(!selected.enabled)}
                  disabled={Boolean(busy)}
                >
                  {selected.enabled ? "Disable" : "Enable"}
                </button>
                <button
                  class="danger-button"
                  onClick={() => void remove()}
                  disabled={Boolean(busy)}
                >
                  Delete
                </button>
              </div>
            )}
          </header>

          {(creating || selected) && (
            <form
              onSubmit={(event) => {
                event.preventDefault();
                void save();
              }}
            >
              {!creating && selected && (
                <div class="mcp-server-summary">
                  <div>
                    <StatusBadge state={serverStatus(selected)} />
                    <span>
                      {selected.transport === "stdio"
                        ? "Local stdio"
                        : "Streamable HTTP"}
                    </span>
                    <i>·</i>
                    <span>
                      {selected.tool_count}{" "}
                      {selected.tool_count === 1 ? "tool" : "tools"}
                    </span>
                  </div>
                  {selected.missing_env.length > 0 && (
                    <p class="field-warning">
                      Missing environment variables:{" "}
                      {selected.missing_env.join(", ")}
                    </p>
                  )}
                  {selected.error && (
                    <p class="mcp-server-error">{selected.error}</p>
                  )}
                  {selected.tools.length > 0 && (
                    <details class="mcp-tools">
                      <summary>Exposed tools</summary>
                      <div class="mcp-tool-chips">
                        {selected.tools.map((tool) => (
                          <code key={tool}>{tool}</code>
                        ))}
                      </div>
                    </details>
                  )}
                </div>
              )}

              {testResult && (
                <div
                  class={`form-message ${
                    testResult.ok
                      ? "form-message--success"
                      : "form-message--error"
                  }`}
                >
                  <strong>
                    {testResult.ok ? "Connection succeeded" : "Connection failed"}
                  </strong>
                  {testResult.ok && (
                    <span>
                      {" "}
                      · {testResult.tool_count}{" "}
                      {testResult.tool_count === 1 ? "tool" : "tools"}
                      {testResult.latency_ms !== null
                        ? ` · ${testResult.latency_ms} ms`
                        : ""}
                    </span>
                  )}
                  {testResult.error && <p>{testResult.error}</p>}
                  {testResult.tools.length > 0 && (
                    <div class="mcp-tool-chips">
                      {testResult.tools.map((tool) => (
                        <code key={tool}>{tool}</code>
                      ))}
                    </div>
                  )}
                </div>
              )}

              <div class="form-grid">
                <label>
                  <span>Name</span>
                  <input
                    value={draft.name}
                    disabled={!creating}
                    required
                    onInput={(event) =>
                      updateDraft("name", event.currentTarget.value)
                    }
                    placeholder="github"
                  />
                </label>
                <label>
                  <span>Transport</span>
                  <select
                    value={draft.transport}
                    onChange={(event) =>
                      updateDraft(
                        "transport",
                        event.currentTarget.value as Transport,
                      )
                    }
                  >
                    <option value="stdio">stdio · local command</option>
                    <option value="http">Streamable HTTP · remote URL</option>
                  </select>
                </label>

                {draft.transport === "stdio" ? (
                  <>
                    <label class="form-grid__wide">
                      <span>Command</span>
                      <input
                        value={draft.command}
                        required
                        onInput={(event) =>
                          updateDraft("command", event.currentTarget.value)
                        }
                        placeholder="npx, docker, python…"
                      />
                    </label>
                    <label class="form-grid__wide">
                      <span>
                        Working directory <small>optional</small>
                      </span>
                      <input
                        value={draft.cwd}
                        onInput={(event) =>
                          updateDraft("cwd", event.currentTarget.value)
                        }
                        placeholder="/path/to/project"
                      />
                    </label>
                    <div class="form-grid__wide mcp-repeatable">
                      <span class="mcp-field-label">
                        Arguments <small>passed to the command in order</small>
                      </span>
                      {draft.args.map((arg, index) => (
                        <div class="repeatable-row" key={index}>
                          <input
                            aria-label={`Argument ${index + 1}`}
                            value={arg}
                            onInput={(event) =>
                              setDraft((current) => ({
                                ...current,
                                args: current.args.map((value, position) =>
                                  position === index
                                    ? event.currentTarget.value
                                    : value,
                                ),
                              }))
                            }
                            placeholder="--arg"
                          />
                          <button
                            type="button"
                            class="repeatable-row__remove"
                            aria-label={`Remove argument ${index + 1}`}
                            onClick={() =>
                              setDraft((current) => ({
                                ...current,
                                args: current.args.filter(
                                  (_, position) => position !== index,
                                ),
                              }))
                            }
                          >
                            ×
                          </button>
                        </div>
                      ))}
                      <button
                        type="button"
                        class="mcp-add-row"
                        onClick={() =>
                          setDraft((current) => ({
                            ...current,
                            args: [...current.args, ""],
                          }))
                        }
                      >
                        + Add argument
                      </button>
                    </div>
                    <KeyValueEditor
                      className="form-grid__wide"
                      label="Environment variables"
                      hint="values may use ${VAR} references"
                      rows={draft.env}
                      onChange={(rows) => updateDraft("env", rows)}
                      mode="string"
                      keyPlaceholder="NAME"
                      valuePlaceholder="value"
                    />
                  </>
                ) : (
                  <>
                    <label class="form-grid__wide">
                      <span>Server URL</span>
                      <input
                        value={draft.url}
                        required
                        onInput={(event) =>
                          updateDraft("url", event.currentTarget.value)
                        }
                        placeholder="https://example.com/mcp"
                      />
                    </label>
                    <KeyValueEditor
                      className="form-grid__wide"
                      label="HTTP headers"
                      hint="values may use ${VAR} references"
                      rows={draft.headers}
                      onChange={(rows) => updateDraft("headers", rows)}
                      mode="string"
                      keyPlaceholder="Header"
                      valuePlaceholder="value"
                    />
                  </>
                )}
              </div>

              <label class="check-row">
                <input
                  type="checkbox"
                  checked={draft.enabled}
                  onChange={(event) =>
                    updateDraft("enabled", event.currentTarget.checked)
                  }
                />
                Enabled — connect to this server and expose its tools
              </label>

              {!creating && (
                <p class="mcp-secret-hint">
                  Existing secret values are hidden. Leave a{""}
                  <code>********</code> value unchanged to keep it, or enter a
                  new value to replace it. A masked URL is also preserved when
                  unchanged.
                </p>
              )}

              {error && (
                <div class="form-message form-message--error">{error}</div>
              )}
              {notice && (
                <div class="form-message form-message--success">{notice}</div>
              )}

              <footer class="form-footer">
                {creating && (
                  <button
                    type="button"
                    onClick={() => {
                      setCreating(false);
                      setSelectedName(servers[0]?.name ?? "");
                    }}
                  >
                    Cancel
                  </button>
                )}
                <button
                  class="primary-button"
                  type="submit"
                  disabled={Boolean(busy)}
                >
                  {busy === "save"
                    ? "Saving…"
                    : creating
                      ? "Add server"
                      : "Save changes"}
                </button>
              </footer>
            </form>
          )}

          {!creating && !selected && (
            <div class="empty-selection">
              Select an MCP server or add a new one.
            </div>
          )}
        </section>
      </div>
      {inventory?.config_path && (
        <p class="profile-path">MCP config · {inventory.config_path}</p>
      )}
    </div>
  );
}