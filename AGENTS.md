# AGENTS.md

Instructions for agents working in this repository.

## Project purpose

This repo implements **PyAgent**, a lightweight coding agent built with:

- **Textual** for the TUI
- a Python agent loop that streams model output, executes tools, and feeds tool results back to the model
- **multiple model backends**, including native Ollama and OpenAI-compatible endpoints such as OpenAI and vLLM
- both OpenAI-compatible **Chat Completions** and **Responses** API modes
- **named model profiles** stored in JSON so endpoints, API modes, and models can be switched easily

The project is intentionally lightweight. Prefer small, compatible changes over heavy abstractions unless a refactor clearly improves maintainability.

## Stability and compatibility

The repository has an explicit compatibility-first stabilization policy:

- [ARCHITECTURE.md](ARCHITECTURE.md) defines module boundaries and the stable core invariants that require an overhaul review to change.
- [STABILITY.md](STABILITY.md) defines public contracts, pre-1.0 versioning, deprecation, schema compatibility, and the future 1.0 release gate.
- [SECURITY.md](SECURITY.md) defines the local-first, single-user trust model and private reporting process.
- [CHANGELOG.md](CHANGELOG.md) records user-facing changes under `Unreleased`.
- [CONTRIBUTING.md](CONTRIBUTING.md) and [RELEASING.md](RELEASING.md) define PR validation and the manual release process. CI must never publish packages, create tags, or change the version.

Do not change the stable core or public contracts as an incidental refactor. Internal implementation details may evolve behind those contracts. Version 1.0.0 is a future milestone, not part of the current stabilization work.

## Architecture overview

Core files:

- `pyagent/main.py` — the unified CLI entry point (argparse) that dispatches every `pyagent` subcommand; launches the TUI by default; prints via the shared envelope contract
- `pyagent/cli_output.py` + `pyagent/cli_run.py` — the CLI output contract (stdout/stderr separation, `--json` envelope, exit codes, human renderers) and the shared streaming agent-run reporter used by `--prompt`, `agents run`, and `resume --prompt`
- `pyagent/tool_report.py` + `pyagent/mcp_report.py` + `pyagent/profile_views.py` + `pyagent/session_views.py` — shared plain-dict reports/views used by both the CLI and the HTTP API so both surfaces present identical shapes (secrets redacted)
- `pyagent/ui.py` — Textual app, transcript rendering, prompt input, slash commands, prompt history/search, context inspection, scroll behavior
- `pyagent/agent.py` — agent loop, tool-call handling, provider switching, fallback behavior after tool results
- `pyagent/compaction.py` — built-in context compaction (prune old tool outputs, summarize the middle with the active model, loud backstop); off by default via `PYAGENT_COMPACTION`
- `pyagent/tools.py` — tool registry plus built-in tools
- `pyagent/external_tools.py` — discovery, schema cache, and subprocess execution for user-managed tools under `~/.pyagent/tools/`
- `pyagent/mcp_config.py` — `~/.pyagent/mcp.json` IO, validation, `${VAR}` expansion, redaction, tool-name mangling for MCP servers
- `pyagent/mcp_runtime.py` — pooled static MCP sessions plus isolated per-run HTTP auth scopes bridged to sync tool handlers
- `pyagent/scaffold.py` + `pyagent/templates/tool_template.py` — `/tools new` scaffolding
- `pyagent/user_runtime.py` — single source of truth for `~/.pyagent/` paths and runner availability
- `pyagent/config.py` — environment-driven runtime config and system prompt
- `pyagent/model_profiles.py` — loads, validates, atomically saves, and mutates saved model profiles with env fallback
- `pyagent/generation.py` — normalized generation (sampling) parameters: validation, per-key layer merging, per-backend filtering/mapping
- `pyagent/api.py` + `pyagent/client.py` — FastAPI server with optional shared-key bearer authentication and dependency-free synchronous client for regular and SSE-streaming runs, profiles, agent definitions, and managed resources
- `pyagent/streaming.py` — SSE framing, background agent iteration, heartbeat delivery, backpressure, and disconnect cleanup
- `pyagent/run_logging.py` + `pyagent/session_logger.py` — shared per-run lifecycle, safe metadata, versioned JSONL records, UUID filenames, and best-effort diagnostics
- `pyagent/session_store.py` + `pyagent/resume.py` — read-only checkpoint discovery/validation, explicit parent-chain management, and shared fresh-agent restoration for CLI/TUI/API/browser resume
- `web/` + `pyagent/webui/` — Preact/Vite browser UI source and packaged static build served under `/ui/`
- `pyagent/agent_definitions.py` — versioned reusable agent definitions, resource validation, and workspace-bound agent construction
- `pyagent/llm_client.py` — provider/API-mode-specific clients, request adapters, and streaming normalization
- `pyagent/project_context.py` — loads always-on `AGENTS.md` instructions into the system prompt and wires the available-skills catalog
- `pyagent/skills.py` — Agent Skills (https://agentskills.io) support: `SKILL.md` discovery, lenient frontmatter parsing, `<available_skills>` catalog rendering, and `SkillSession` backing the built-in `activate_skill` tool (activation state, dedup, resource listing)
- `examples/tools/search_hf_datasets.py` — reference UV-script tool users can copy into `~/.pyagent/tools/`
- `test_agent.py` + `test_run_logging.py` + `test_sessions.py` + `test_session_api.py` + `test_mcp.py` + `test_cli.py` + `test_generation.py` + `test_skills.py` + `test_compaction.py` — unit and integration tests

## Development priorities

When making changes, prefer these goals:

1. Keep the TUI responsive and simple.
2. Preserve streaming behavior.
3. Prefer dedicated tools over shell-based workarounds.
4. Keep tool behavior explicit and testable.
5. Keep provider-specific behavior contained in the client/profile layer where practical.

## Tooling expectations inside this repo

### Prefer purpose-built tools

If implementing agent-facing capabilities, prefer:

- search tools over shell grep
- file editing tools over raw shell edits
- config-driven behavior over hard-coded toggles

### MCP (Model Context Protocol)

- MCP support lives in `pyagent/mcp_config.py` (config file handling) and `pyagent/mcp_runtime.py` (pooled client sessions). Servers are configured in `~/.pyagent/mcp.json` (or `$PYAGENT_USER_DIR/mcp.json`) under the `mcpServers` key; stdio and Streamable HTTP transports are supported. Project-local MCP config is deliberately unsupported for now.
- The MCP SDK is imported lazily inside the runtime module; config parsing and the tool registry must not depend on it. The `mcp` package is a core dependency (`mcp>=2.0`).
- MCP servers run **untrusted code (stdio) or arbitrary endpoints (HTTP) with the user's privileges**. Never add auto-discovery of project-local config, credential forwarding, or any sandbox bypass without explicit design review.
- MCP tools are namespaced `mcp__<server>__<tool>` (sanitized, ≤64 chars) and registered in the same `ToolRegistry` with origin `mcp`. Precedence is built-in > external > MCP; collisions are reported. Tool allowlists (agent definitions) support globs such as `mcp__github__*`.
- Static-credential sessions are pooled process-wide and keyed by a fingerprint of the expanded config; `Agent`s share them. Connections are established lazily but eagerly at agent construction (pooled across agents). Broken servers are reported per-server and must never break agent construction or other servers.
- HTTP MCP servers may set `require_per_run_auth: true`. API callers then pass `mcp_auth: {"<server>": {"headers": {...}}}` on each run/resume request (all four execution routes) and optionally on agent validation. `false`/omitted permits per-run headers but falls back to static credentials only when the caller supplies none; rejected user credentials never fall back to defaults. Required-auth servers do not merge static headers. Unknown/disabled/stdio servers are rejected. Per-run sessions are ephemeral, user-isolated, never inserted into the global pool, and closed on every run exit path. Per-user `tools/list` results are honored; named-agent allowlists remain strict against the tools visible to that user.
- Per-run MCP credentials must never be written to logs, checkpoints, SSE, API responses, validation errors, or disk. Redact exact values from MCP tool output/errors, keep them out of fingerprints/filenames, and use owner-task teardown for ephemeral HTTP sessions so anyio cancel scopes close in the task that opened them. Browser-originated runs stay on static MCP configuration; `PyAgentClient` passes `mcp_auth=` explicitly.
- `PYAGENT_MCP_ENABLED` (default on), `PYAGENT_MCP_CONNECT_TIMEOUT` (15s), `PYAGENT_MCP_CALL_TIMEOUT` (60s). `/mcp` (TUI), `pyagent mcp ...` (CLI), and the `/mcp` HTTP endpoints manage the same file; `/mcp reload` reconnects and rebuilds the registry.
- Redaction: API/TUI output masks `env`/`headers` values and URL credentials/query strings. Never log raw MCP config values, and keep `${VAR}` indirection as the documented way to pass secrets.
- stdio server stderr goes to `~/.pyagent/logs/mcp-<server>-<hash>.log`, never to the TUI or response stdout.
- New MCP work should extend `test_mcp.py` (config parsing, pooling, registry integration, API/TUI surfaces) rather than adding ad hoc coverage elsewhere.

### Built-in vs user-managed tools

Built-in tools live in `pyagent/tools.py`. They are stable, in-process, and ship with the core install.

User-supplied tools belong under `~/.pyagent/tools/` as standalone UV scripts (PEP 723 + click) and should **not** be added to `pyagent/tools.py`. Discovery and execution live in `pyagent/external_tools.py`. The contract is `uv run <script> describe` and `uv run <script> invoke --args <json>`. See `README.md` ("Custom tools and skills") and `skills/tools/SKILL.md` for the full layout and contract. Built-ins always win on name collisions; `/tools` reports the conflict.

### Shell safety

`bash` is intentionally restricted by config.
Do not weaken shell safety casually.
If you change shell policy, update:

- `pyagent/config.py`
- `pyagent/tools.py`
- `README.md`
- tests in `test_agent.py`

## UI conventions

In `pyagent/ui.py`:

- Keep transcript rendering compact.
- Avoid overly noisy status text.
- Keep prompt controls discoverable in the prompt subtitle.
- Preserve current keybindings unless there is a strong reason to change them.
- Be careful with Textual layout defaults; `height: auto` matters for expanding message widgets.

If touching scroll behavior, test manually in the running TUI.

For the browser UI:

- Keep Node/Vite as development-only tooling; runtime wheels must contain `pyagent/webui/dist/` and must not require Node.
- Keep API documentation available at `/docs`; browser routes and SPA fallback stay scoped to `/ui/`.
- Consume streaming runs with POST `fetch()` and the incremental SSE parser, not `EventSource`.
- Preserve secret-safe profile edits: blank secrets are omitted, explicit clears are `null`, and redacted mappings are not replaced implicitly.
- Keep conversation history browser-local (IndexedDB with the current fallback) unless server-side persistence is explicitly designed.
- Run `cd web && npm run typecheck && npm test && npm run build` after frontend changes and commit the refreshed `pyagent/webui/dist/` assets.

## Agent loop conventions

In `pyagent/agent.py`:

- The model may stop after a tool call with an incomplete answer.
- Preserve the existing fallback behavior that appends tool output when needed.
- If changing message history or system prompt composition (which now includes loading from a configurable file), make sure project context still gets applied after reset.
- Compaction (`pyagent/compaction.py`) rewrites stored history only at loop-iteration boundaries and only when `PYAGENT_COMPACTION` is on (or `/compact` is used). The system message and the first user message are pinned and never summarized; a keep-recent window stays verbatim; provider-reported token usage (when available) calibrates the local estimate. Compaction messages use `COMPACTION_MARKER`; keep that marker stable or resume warnings and rolling summaries break. Tool-call/tool-result blocks are never split.
- Keep provider-specific request/stream formatting out of the core loop when possible. Provider-specific reasoning is surfaced to the loop only as `{"thinking": ...}` chunks and forwarded as `thinking_delta` events; the loop never merges reasoning into `assistant_message["content"]` or appends it to `self.messages`. The Responses client keeps raw reasoning items only to satisfy provider tool-continuation requirements.
- HTTP streams emit versioned SSE events with one terminal `done` or `error`; preserve pre-stream HTTP errors, tool-call IDs, debug opt-in, and agent cleanup on disconnect.
- `PYAGENT_LOGGING` defaults off and controls one JSONL file per prompt/run across TUI, CLI, and API. `/logging` overrides the TUI preference between runs. Keep run IDs identical across API/SSE/file records, use exclusive UUID filenames, and never append a new run to an old log.
- Run logs have a versioned schema and final history checkpoint; capture messages as produced (before any compaction rewrites history), preserve tool-call IDs, and record compaction passes as `compaction` records; distinguish completed/failed/cancelled/incomplete runs. All resume entry points share `session_store.py` and `resume.py` and support completed checkpoints only; interrupted-run recovery and legacy import are not implemented. Do not infer ancestry between separate API requests.
- `PYAGENT_SESSION_API` defaults off and separately gates sensitive HTTP checkpoint listing/detail and all four `resume_from_run_id` execution routes. Capabilities may be inspected without reading logs. Use UUID-only HTTP lookup, no-store responses, allowlisted metadata, pre-stream validation, and no log-file path disclosure. Reject resume combined with explicit `messages`/`skills` (even empty); enforce named route/revision/workspace identity. This opt-in is independent of, and not a substitute for, server authentication.
- `PYAGENT_SERVER_API_KEY` optionally protects `pyagent serve` with a shared `Authorization: Bearer` token; unset or empty means no authentication. Keep enforcement in default-deny HTTP middleware, with only `/`, `/ui` and its static/SPA paths, `/health`, `/docs`, `/docs/oauth2-redirect`, `/redoc`, and `/openapi.json` public. `/version` and all data/action APIs stay protected. Never accept query-string tokens or log the key. The web UI keeps the token in memory only; `PyAgentClient(..., api_key=...)` is explicit and does not read the environment implicitly. This does not apply to the local TUI/CLI or `pyagent web`.
- `log_saved` is true only after completed-log write/close succeeds; SSE completion metadata is assembled by the producer after cleanup. Browser checkpoint imports create new local conversations, never silently mix history modes or reuse an old checkpoint after interruption/unsaved execution. Local forks require explicit confirmation and warn about changed permissions/unknown side effects. Preserve IndexedDB storage, runtime pinning, stale-response guards, and feature negotiation before resume POSTs to older servers.
- Resume restores only validated `run_end.messages` into a fresh agent, rebuilding current trusted instructions/resources and enforcing current policy plus saved restrictions. Never replay historical tools/hooks, invent tool results, append to source logs, or require ancestors to exist. New prompts get fresh IDs linked to the selected checkpoint. Keep discovery read-only, bounded, and off the TUI event loop; preserve the active conversation if candidate restoration fails. Named revisions and absolute workspaces remain pinned; recorded relative workspaces are already resolved.
- Logging must not fail the run, leak credential configuration in metadata, write diagnostics to response stdout, or close a producer-owned log from a disconnect consumer. Extension logs outside an active run are no-ops.

## Model/profile conventions

- Keep profile storage simple and file-based.
- **Generation (sampling) parameters** have one normalized shape everywhere (`generation` object): `temperature`, `top_p`, `top_k`, `max_tokens` (`-1` = unlimited), `seed`, `frequency_penalty`, `presence_penalty`, `stop`, plus an `extra` passthrough object. Validation is strict and lives in `pyagent/generation.py`; unknown keys are rejected, reserved request-body keys are blocked, and unsupported keys per backend are dropped with warnings, never sent to the server.
- Generation layers merge **per key** in the order `profile < agent definition < session/per-request`; `null` deletes a lower-layer key, `{}` clears a layer, `{"extra": {}}` clears only `extra`. Stored profiles/definitions never contain `null`; `null` is only valid in update/request deltas.
- `max_tokens` unset or `-1` means unlimited output; Ollama always receives `num_predict: -1` explicitly when no cap is configured. The compaction client defaults to `temperature: 0` unless a temperature is configured.
- Resume does not resurrect the generation recorded in run metadata; it re-resolves from current configuration plus any request-level override. Run logs record the effective generation in `runtime_metadata`.
- OpenAI-compatible profiles select `chat_completions` (default) or `responses` with `api_mode`; native Ollama only accepts the default mode.
- **Thinking/reasoning** is a first-class profile field (`thinking`): `off` (default), `auto`, `low`, `medium`, or `high`. `auto` sends `think: true` to native Ollama and `reasoning: {"summary": "auto"}` to Responses; `low`/`medium`/`high` also map to Ollama's `think` level, Chat Completions' `reasoning_effort`, and Responses' `reasoning.effort`. `PYAGENT_THINKING` supplies the fallback for env-derived profiles; it is not read when a profile file exists. The `thinking` field is applied after `generation` payloads are merged, so it wins over `generation.extra`; use `thinking: off` plus `generation.extra` for raw provider-specific reasoning knobs.
- Reasoning reaches the UI as `thinking_delta` events (TUI, web, `--show-thinking`, SSE) and is recorded in `run_end.thinking` in run logs. It is display data: it is never appended to model-visible `messages`, never restored on resume, and never sent back to the provider on later turns. OpenAI generally exposes reasoning summaries, not raw chain-of-thought.
- Prefer JSON over new dependencies.
- Prefer `api_key_env` over inline secrets in examples and docs.
- Profile API responses must never expose inline API keys and must redact credential-like header/transport values.
- Profile API updates are partial; omitted values preserve stored settings, including secrets, while explicit `null` clears credential fields.
- Make profile switching explicit in the UI rather than relying on hidden env-only state; API responses distinguish the stored default from a `PYAGENT_PROFILE` override.
- If changing profile semantics, update `README.md`, `AGENTS.md`, and relevant skills docs.

## Project-context loading

This repo auto-loads always-on instructions from two layered sources:

- **User-global** (loaded first):
  - `~/.pyagent/AGENTS.md`
- **Project-local** (loaded next, layered on top):
  - `AGENTS.md`

Skills follow the [Agent Skills](https://agentskills.io) open standard: a skill is a directory containing a `SKILL.md` with YAML frontmatter (`name`, `description`; optional `license`, `compatibility`, `metadata`, `allowed-tools`) plus optional `scripts/`/`references/`/`assets/` directories. Skills are **not** loaded into the system prompt by default; the model activates them on demand via the built-in `activate_skill` tool.

- **User skills**:
  - `~/.pyagent/skills/<name>/SKILL.md` (PyAgent)
  - `~/.agents/skills/<name>/SKILL.md` (cross-client)
- **Project skills**:
  - `<project>/.pyagent/skills/<name>/SKILL.md` (PyAgent)
  - `<project>/.agents/skills/<name>/SKILL.md` (cross-client)
  - `<project>/skills/<name>/SKILL.md` (plain layout)

Catalog and activation behavior:

- The system prompt carries an `<available_skills>` catalog (name + description) only when at least one valid skill exists. Activated skills are marked in `run_metadata["skills_activated"]` and are exempt from compaction pruning/summarization.
- Project skills are **auto-trusted** for the current workspace (no confirmation); `/skills list` flags them. They still require activation before their content reaches the model.
- Scoped IDs are `user:<name>` / `project:<name>`; bare names resolve project-first. Scoped IDs remain stable for agent definitions and resume.
- Eager loading (system prompt, up front) remains available via `/skills load <id>`, CLI `--skills`, agent-definition `skills`, and the API `skills` field; it is the right choice when a skill is definitely needed. Activated, not eager, is the default path.
- Flat `.md`/`.skill` skill files are no longer discovered; migrate by moving each into `<name>/SKILL.md` with frontmatter.
- Precedence within a scope: PyAgent-native root, then `.agents`, then plain `skills/`; first match wins with a diagnostic. Project skills shadow same-named user skills everywhere except explicit `user:` scoping.
- Extensions may still inject `~/.pyagent/extensions/<ext>/skills/<key>.md` per turn via `ctx.add_skill` — that is a separate, extension-scoped mechanism, not user/project skills.

If you change this behavior:

- keep limits on prompt/context size (per-section budgets must stay)
- keep startup loading transparent in the UI
- keep skill activation deduped per session and exempt from compaction
- preserve `/reload_context` and `/context`, including the global-vs-project labelling
- update tests and docs

## Testing requirements

For any non-trivial change, run:

```bash
python -m py_compile pyagent/*.py test*.py
python -m unittest -v
```

If you change only a subset of files, still prefer running the full test suite unless the user explicitly wants a minimal pass.

For frontend changes, also run:

```bash
cd web
npm ci
npm run typecheck
npm test
npm run build
```

Commit the refreshed `pyagent/webui/dist/` assets with frontend changes. GitHub Actions runs the Python matrix, frontend checks, and a clean distribution/install smoke test on pull requests and pushes to `main`; it never publishes packages, creates tags, or changes the package version.

## Documentation requirements

If behavior changes for users, update `README.md`.

Examples:

- new slash commands
- changed slash-command output or suggestions
- new tools or tool semantics (built-in, external, or MCP)
- new env vars (including `PYAGENT_USER_DIR`, `PYAGENT_USER_TOOLS_ENABLED`, `PYAGENT_USER_TOOL_TIMEOUT`, `PYAGENT_USER_TOOL_DESCRIBE_TIMEOUT`, `PYAGENT_TOOL_RUNNER`)
- changed keybindings
- project-context loading behavior or user-global skills
- external tool contract / UV-script schema
- provider/profile configuration
- profile reload or in-TUI profile editing behavior
- public CLI, API, SSE, schema, tool, or extension contracts covered by `STABILITY.md`

For every user-visible change, add an entry under `Unreleased` in `CHANGELOG.md`. Use the `Security` category for vulnerability fixes and call out migration or compatibility impacts explicitly.

## Coding style

- Keep functions small and direct.
- Prefer clear helper methods over clever inline logic.
- Match existing style and typing patterns.
- Avoid introducing dependencies unless clearly justified.
- Add tests for bug fixes and new behavior.

## Good next-step areas

Changes in these areas are generally welcome if requested:

- model profile UX
- provider extensibility
- better search/edit primitives
- safer shell execution
- improved slash commands and history
- cleaner UI rendering
- stronger tests
- better project-context loading
- richer user-extension layer (template improvements, additional reference tools under `examples/tools/`)

## Avoid

- large framework-style rewrites without clear need
- weakening shell safety by default
- breaking current slash commands / keybindings silently
- replacing dedicated tools with shell-only logic
- removing tests to make refactors easier
- adding user-managed tools to `pyagent/tools.py` instead of the persistent `~/.pyagent/tools/` layer
- pulling heavy optional dependencies into the core install when they belong in a per-tool PEP 723 block
