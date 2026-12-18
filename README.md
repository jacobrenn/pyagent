# PyAgent

PyAgent is a lightweight coding agent with a terminal UI, streaming model responses, tool use, layered project instructions, and switchable model profiles.

It is built with [Textual](https://textual.textualize.io/) and supports native Ollama chat endpoints plus both the OpenAI-compatible Chat Completions and Responses APIs.

## Quickstart

### 1. Install

```bash
pip install pyagent-harness
```

For the optional HTTP API server, install the API extra:

```bash
pip install pyagent-harness[api]
```

### 2. Configure a model

PyAgent looks for model profiles at:

```text
~/.pyagent/profiles.json
```

Create a minimal Ollama profile:

```json
{
  "default_profile": "local-qwen",
  "profiles": {
    "local-qwen": {
      "provider": "ollama",
      "base_url": "http://localhost:11434",
      "model": "qwen2.5-coder:7b"
    }
  }
}
```

Or a minimal OpenAI profile:

```json
{
  "default_profile": "openai-mini",
  "profiles": {
    "openai-mini": {
      "provider": "openai",
      "api_mode": "responses",
      "base_url": "https://api.openai.com/v1",
      "model": "gpt-4.1-mini",
      "api_key_env": "OPENAI_API_KEY"
    }
  }
}
```

Then run:

```bash
pyagent
```

You can also run one prompt and exit:

```bash
pyagent --prompt "Summarize this repository"
```

## What PyAgent does

- Provides a **streaming Textual TUI** for chat-based coding work.
- Supports **tool calling** for shell commands, file listing/search, text search, file reads/writes/appends/edits, and arithmetic.
- Supports **text-only mode** by disabling model tool calling for a session.
- Uses **Markdown rendering** for assistant and tool messages, with a plain-text fallback for fenced code blocks containing very long lines so transcript content does not get clipped.
- Loads **named model profiles** from JSON for easy switching between local and remote endpoints.
- Stores **versioned agent definitions** that compose profiles, prompts, skills, tool allowlists, workspaces, and run limits.
- Supports **Ollama** natively and **OpenAI-compatible** providers through the OpenAI Python SDK.
- Loads layered always-on instructions from user-global and project-local `AGENTS.md` files, with [Agent Skills](https://agentskills.io) (`SKILL.md` directories) the model can activate on demand or you can load explicitly.
- Supports persistent **custom tools and skills** under `~/.pyagent/`, safe from package upgrades.
- Speaks the **Model Context Protocol (MCP)**: any MCP server (stdio or Streamable HTTP) you configure becomes a source of first-class, model-callable tools.
- Includes optional **single-shot CLI**, **HTTP API**, **Python client**, and **browser-hosted TUI** modes.

## Stability, architecture, and security

PyAgent remains pre-1.0. The stabilization policy makes the existing architecture and public behavior explicit without freezing internal implementation details:

- [ARCHITECTURE.md](ARCHITECTURE.md) maps the module boundaries and stable core invariants.
- [STABILITY.md](STABILITY.md) defines public compatibility surfaces, versioning, deprecation, and overhaul review rules.
- [SECURITY.md](SECURITY.md) documents the local-first, single-user trust model and private vulnerability reporting.
- [CHANGELOG.md](CHANGELOG.md) records user-facing changes and migration notes.

The HTTP API is intended for trusted environments unless authentication and network controls are configured. Multi-tenant isolation is not a goal.

## Installation

### Standard install

```bash
pip install pyagent-harness
```

### Install with HTTP API support

```bash
pip install pyagent-harness[api]
```

The API extra installs FastAPI and Uvicorn for `pyagent serve`.

### Developer install from a checkout

```bash
python -m pip install -e .
```

With API support:

```bash
python -m pip install -e '.[api]'
```

Non-editable local install:

```bash
python -m pip install .
```

With API support:

```bash
python -m pip install '.[api]'
```

If you only want dependencies without installing the package entry point:

```bash
pip install -r requirements.txt
```

## Model profiles

PyAgent loads named model profiles from JSON. By default it reads:

```text
~/.pyagent/profiles.json
```

Override that path with:

```bash
export PYAGENT_MODEL_PROFILES_PATH=/path/to/profiles.json
```

A sample profile file is included as [`models.example.json`](models.example.json).

### Profile file example

```json
{
  "default_profile": "local-qwen",
  "profiles": {
    "local-qwen": {
      "provider": "ollama",
      "base_url": "http://localhost:11434",
      "model": "qwen2.5-coder:7b"
    },
    "openai-gpt4": {
      "provider": "openai_compatible",
      "api_mode": "responses",
      "base_url": "https://api.openai.com/v1",
      "model": "gpt-4.1",
      "api_key_env": "OPENAI_API_KEY"
    },
    "vllm-local": {
      "provider": "vllm",
      "api_mode": "chat_completions",
      "base_url": "http://localhost:8000/v1",
      "model": "Qwen/Qwen2.5-Coder-32B-Instruct",
      "api_key_env": "VLLM_API_KEY"
    }
  }
}
```

Supported provider values:

- `ollama`
- `openai_compatible`
- `openai`
- `vllm`

`openai` and `vllm` are treated as OpenAI-compatible providers.

### OpenAI API modes

OpenAI-compatible profiles accept an `api_mode` field:

- `chat_completions` — use `/v1/chat/completions`; this is the default when the field is omitted
- `responses` — use `/v1/responses`

Both modes support streaming text and PyAgent function tools. The Responses adapter translates PyAgent's chat-shaped history and tool schemas into Responses input items, and preserves raw response output during immediate tool continuations so reasoning items are not discarded. Conversation history remains locally controlled rather than relying on `previous_response_id`. Every Responses request sets `store=false`; this is always enforced and is not profile-configurable.

Use `responses` only with an endpoint that implements the Responses API. OpenAI supports it, while support in vLLM and other OpenAI-compatible servers depends on the server and version. There is intentionally no automatic fallback to Chat Completions when a Responses request fails.

### Thinking / reasoning

Profiles can request reasoning with the `thinking` field:

- `off` (default) — send no reasoning-specific request parameters.
- `auto` — enable the provider's default reasoning behavior where PyAgent can do so without an effort value.
- `low`, `medium`, `high` — request an effort level on backends that support one.

The mapping is provider-specific:

| Mode | Native Ollama | Chat Completions | Responses |
| --- | --- | --- | --- |
| `auto` | `think: true` | no extra parameter | `reasoning: {"summary": "auto"}` |
| `low` / `medium` / `high` | `think: "<level>"` | `reasoning_effort: "<level>"` | `reasoning: {"summary": "auto", "effort": "<level>"}` |

Ollama's level values require a model that supports them. OpenAI-compatible servers differ: many accept `reasoning_effort`, while others ignore it or use provider-specific controls through `generation.extra`. PyAgent reads common streamed reasoning fields (`message.thinking` for Ollama, `delta.reasoning_content` / `delta.reasoning` for Chat Completions, and reasoning summary/text events for Responses).

Reasoning is **display data, not conversation content**. It is streamed separately from answer text, is not appended to model-visible history, and is not replayed on later turns. OpenAI generally exposes reasoning summaries rather than hidden chain-of-thought; Ollama and DeepSeek/vLLM-style endpoints may expose their native reasoning text. Support depends on the model and server.

Display surfaces:

- TUI: thinking blocks are shown by default; toggle them with `Ctrl+T` or `/thinking on|off`.
- CLI: pass `--show-thinking`; human-readable reasoning goes to stderr so stdout remains the final answer. JSON output adds `thinking` to the final result and `thinking_delta` events when streaming.
- Web UI: reasoning appears in a collapsible Thinking block above the answer.
- API: non-streaming responses include `thinking`; SSE streams emit `thinking_delta` and include `thinking` on the terminal `done` event.
- Run logs: `run_end.thinking` records reasoning separately from the resumable `messages` history.

### API keys

Profiles can specify either:

- `api_key` — inline secret value
- `api_key_env` — environment variable name to read at runtime

Using `api_key_env` is recommended. Inline secrets in config files age about as well as milk.

For local OpenAI-compatible servers that do not require authentication, omit both fields.

### Extra headers and HTTP transport options

Profiles may include:

- `headers` — extra HTTP headers to send with requests
- `httpx_kwargs` — keyword arguments passed to `httpx.Client` for OpenAI-compatible providers only
- `http_kwargs` — legacy alias for `httpx_kwargs`; still accepted, but not recommended

If both `httpx_kwargs` and `http_kwargs` are present, `httpx_kwargs` wins.

Example:

```json
{
  "default_profile": "local-vllm",
  "profiles": {
    "local-vllm": {
      "provider": "vllm",
      "base_url": "https://localhost:8000/v1",
      "model": "Qwen/Qwen2.5-Coder-32B-Instruct",
      "httpx_kwargs": {
        "verify": false
      }
    }
  }
}
```

### Managing profiles from the CLI

You can manage your model profiles directly from the CLI without editing the JSON file. `profiles list` and `profiles show` redact secrets; `profiles models` asks the endpoint which models it exposes:

```bash
pyagent profiles list
pyagent profiles show my-model
pyagent profiles create --name my-model --provider ollama --model gemma4:latest
pyagent profiles create --name openai-responses --provider openai --model gpt-4.1-mini --api-mode responses --api-key-env OPENAI_API_KEY
pyagent profiles update my-model --model gemma4:9b
pyagent profiles models my-model
pyagent profiles default my-model
pyagent profiles remove my-model   # the default profile cannot be removed
```

Options for `profiles create`:
- `--base-url` / `--base_url` — endpoint base URL; defaults to the provider's standard URL
- `--api-mode` / `--api_mode` — `chat_completions` (default) or `responses`
- `--thinking` — `off` (default), `auto`, `low`, `medium`, or `high` (see "Thinking / reasoning")
- `--api-key-env` / `--api_key_env` — environment variable containing the API key
- `--generation` — JSON object of generation defaults, e.g. `'{"temperature": 0.2}'` (see "Generation parameters")

`profiles update` performs a partial update: omitted fields keep their stored values (including secrets), and repeatable `--header` / `--httpx-kwargs` replace the whole map. Pass `--clear-api-key`, `--clear-api-key-env`, `--clear-headers`, or `--clear-httpx-kwargs` to remove stored values explicitly. `--generation` merges per key into the stored object (a key set to JSON `null` deletes it); `--clear-generation` removes the whole stored object.

### Fallback profile from environment

If the profile file does not exist, PyAgent creates an implicit `default` profile from environment variables:

- `PYAGENT_PROFILE`
- `PYAGENT_PROVIDER`
- `PYAGENT_MODEL`
- `PYAGENT_BASE_URL`
- `PYAGENT_API_MODE` (`chat_completions` or `responses`)
- `PYAGENT_THINKING` (`off`, `auto`, `low`, `medium`, or `high`)
- `PYAGENT_API_KEY`
- `PYAGENT_API_KEY_ENV`

## Generation parameters

PyAgent can send sampling parameters with each model request. Parameters are configured with one normalized `generation` JSON object, which may be set in up to three layered places. Layers merge **per key**, highest precedence first:

1. **Per-run / per-session override** — the `generation` field on API requests, `--generation` on the CLI, or `/generation set` in the TUI
2. **Agent definition** — the `generation` field of a stored agent definition
3. **Model profile** — the `generation` field of the profile (see `models.example.json`)

A layer may delete a key from lower layers by setting it to `null` (`{"seed": null}`), and an empty object clears the layer entirely (see clearing rules below). PyAgent never invents a default; with no `generation` configured anywhere, requests behave as before, with one deliberate exception described under "Unlimited output tokens".

### The normalized `generation` object

Supported keys (validated; unknown keys are rejected):

| Key | Type | Range / notes |
|---|---|---|
| `temperature` | number | 0–2 |
| `top_p` | number | 0–1 |
| `top_k` | integer | ≥ 0; `0` disables Top-K on Ollama |
| `max_tokens` | integer | ≥ 1, or `-1` for unlimited |
| `seed` | integer | any |
| `frequency_penalty` | number | −2–2 |
| `presence_penalty` | number | −2–2 |
| `stop` | string or list of strings | max 4 entries |
| `extra` | object | provider-specific passthrough |

`extra` is the escape hatch for provider-specific knobs (for example Ollama's `repeat_penalty`, or vLLM's `min_p`). It is passed through to the request body — Ollama receives it inside `options`, the OpenAI-compatible backends receive it top-level — with two guards: reserved request-body keys (`model`, `messages`, `input`, `stream`, `stream_options`, `tools`, `tool_choice`, `instructions`, `store`) cannot be overridden, and `extra` may not re-declare a known generation key (set it directly instead).

Example profile:

```json
{
  "default_profile": "local-qwen",
  "profiles": {
    "local-qwen": {
      "provider": "ollama",
      "base_url": "http://localhost:11434",
      "model": "qwen2.5-coder:7b",
      "generation": {
        "temperature": 0.2,
        "top_p": 0.9,
        "max_tokens": -1,
        "extra": {"repeat_penalty": 1.1}
      }
    }
  }
}
```

### Backend support and warnings

Not every backend accepts every key. PyAgent drops unsupported keys and reports them as warnings instead of sending a request a strict server would reject:

| Key | Ollama (`options`) | Chat Completions | Responses |
|---|---|---|---|
| `temperature`, `top_p` | ✓ | ✓ | ✓ |
| `top_k` | ✓ | dropped + warning | dropped + warning |
| `max_tokens` | → `num_predict` | → `max_tokens` | → `max_output_tokens` |
| `seed` | ✓ | ✓ | dropped + warning |
| `frequency_penalty`, `presence_penalty` | dropped + warning | ✓ | dropped + warning |
| `stop` | ✓ | ✓ | dropped + warning |
| `extra` | merged into `options` | merged top-level | merged top-level |

Warnings surface in `/generation` output, in the run's `warnings` (HTTP API responses and SSE), and in saved run logs (effective values are recorded in run metadata).

### Unlimited output tokens

`max_tokens: -1` and an unset `max_tokens` both mean *unlimited*:

- Ollama receives `num_predict: -1` **explicitly** whenever no cap is configured (unset behaves the same as `-1`). This guarantees unlimited output rather than inheriting a possibly finite server default — note this is a deliberate behavior change for Ollama profiles that never set a cap.
- The OpenAI-compatible backends simply omit the token cap.

### Compaction

The compaction (summarization) client resolves its own generation object: it defaults to `temperature: 0` for deterministic summaries unless a temperature is explicitly configured in a generation layer, and it maps `max_tokens` to the backend's native limit parameter. `PYAGENT_COMPACTION_MAX_SUMMARY_TOKENS` still bounds summary length.

### Clearing rules

- `null` deletes a key contributed by lower layers: `{"seed": null}` unsets the seed.
- An empty object clears a layer: `{}` as a profile update or agent-definition update removes the stored generation object; `{"extra": {}}` removes only the `extra` sub-object.
- In the HTTP API, omitting the `generation` field preserves the stored value; explicit `null` or `{}` clears it.

### Configuring generation per provider/profile

```bash
pyagent profiles create --name review --provider ollama --model gemma4:latest \
  --generation '{"temperature": 0.1, "max_tokens": 4096}'
pyagent profiles update review --generation '{"seed": null, "top_p": 0.5}'   # per-key merge; null deletes
pyagent profiles update review --clear-generation                            # remove stored defaults
pyagent profiles show review                                                 # shows Generation: ... when set
```

Or in the TUI while creating a profile: `/profile add review provider=ollama model=gemma4:latest generation.temperature=0.1 generation.extra.repeat_penalty=1.1`

### Configuring generation per agent definition

Agent definitions store an optional `generation` object next to `profile`/`model`:

```bash
pyagent agents create reviewer --profile review --generation '{"temperature": 0.1}'
pyagent agents update reviewer --generation '{"top_p": 0.8}'   # replaces the stored object wholesale
pyagent agents update reviewer --clear-generation
```

`pyagent agents update --generation` *replaces* the stored object (like `--skill`/`--tool`); use the HTTP API for per-key merge semantics. The `agents` validate output and `agents run` both honor the stored object.

### Per-session overrides in the TUI

```text
/generation                              — show effective values, sources, and warnings
/generation set temperature 0.2          — set a session override
/generation set extra.min_p 0.05         — provider-specific passthrough
/generation unset temperature            — remove one session override
/generation clear                        — remove all session overrides
```

Session overrides are ephemeral and apply only to the current session; they do not modify the profile or agent definition. When the TUI is attached to an agent definition, `/generation` shows the effective values but `set`/`unset`/`clear` are rejected — update the agent definition or start an ad hoc session instead (same rule as `/model` and `/max_iterations`).

### Per-run overrides over the HTTP API and Python client

`POST /run`, `POST /run/stream`, and the named-agent `POST /agents/{name}/run[/stream]` endpoints accept an optional `generation` object, applied as the top (session) layer — including on checkpoints resumed with `resume_from_run_id`:

```bash
curl -X POST http://127.0.0.1:8000/run \
  -H 'content-type: application/json' \
  -d '{"message": "Summarize this diff", "generation": {"temperature": 0, "max_tokens": 2048}}'
```

Responses include the effective `generation` values (and any dropped-key warnings). The dependency-free Python client mirrors this: `client.run(..., generation={"temperature": 0})`, `stream_run`, `run_agent`, and `stream_agent`. Invalid objects (unknown keys, out-of-range values) are rejected with `400` before any upstream call.

`pyagent resume --prompt ... --generation '{"temperature": 0}'` applies the same override to a resumed checkpoint, and `pyagent --prompt ... --generation '{...}'` applies it to a single-shot run.

### Precedence summary

`per-run/session  >  agent definition  >  profile  >  endpoint defaults`

Resuming a saved checkpoint does **not** resurrect the generation values recorded in the original run's metadata; generation re-resolves from the current profile/definition plus any request-level override, consistent with PyAgent's policy of resuming with current trusted configuration.

## Reusable agent definitions

Agent definitions are versioned JSON resources under:

```text
~/.pyagent/agents/
```

They compose existing PyAgent resources into a reusable role. A definition may select a model profile and override, an installed prompt, explicit skills, a tool allowlist, a workspace, an iteration limit, labels, and capability metadata.

Create and inspect a definition:

```bash
pyagent agents create reviewer \
  --description "Reviews Python changes" \
  --profile openai-mini \
  --prompt-resource reviewer.md \
  --skill code-review \
  --tool read_file \
  --tool find_files \
  --tool search_text \
  --workspace /work/project-a \
  --max-iterations 5 \
  --label team=engineering \
  --capability code-review

pyagent agents list
pyagent agents show reviewer
pyagent agents validate reviewer
```

Tool allowlists accept exact tool names and glob patterns. MCP tools are named `mcp__<server>__<tool>`, so `--tool 'mcp__github__*'` allows every tool from the `github` server. Names that cannot be resolved at validation time are reported as errors, except when MCP discovery itself fails, in which case they produce a warning instead.

Updates create immutable numbered revisions. The current revision is stored as `agents/<name>.json`; historical snapshots are stored under `agents/.revisions/<name>/`.

```bash
pyagent agents update reviewer --model gpt-4.1 --max-iterations 7
pyagent agents revisions reviewer
pyagent agents show reviewer --revision 1
```

### Agent-definition CLI update semantics

`pyagent agents update` is a partial update that always creates a new revision:

- Omitted fields keep their values from the current revision.
- Scalar options such as `--profile`, `--model`, `--prompt-resource`, `--workspace`, and `--max-iterations` replace only that field.
- Repeated `--skill` values replace the complete skill list; they do not append to the existing list.
- Repeated `--tool` values replace the complete tool allowlist; they do not append to it.
- Repeated `--capability` values and `--label KEY=VALUE` values replace their complete collections when supplied.
- `--generation` replaces the stored generation object wholesale (or clears it with `--clear-generation`). Per-key merge with `null` deletion is available through the HTTP API (`PUT /agents/{name}`).
- `--no-tools` stores an empty allowlist and disables model tool calling for that agent. Do not combine it with `--tool`; `--no-tools` takes precedence.
- The agent name and existing revision metadata are immutable.

Changing a profile does not clear an existing model override. Supply both values when moving an overridden agent to a different profile:

```bash
pyagent agents update reviewer \
  --profile hf-inference-providers \
  --model google/gemma-4-31B-it:fastest
```

`agents update` also accepts clear flags for the optional fields: `--clear-description`, `--clear-profile`, `--clear-model`, `--clear-prompt`, `--clear-workspace`, `--clear-max-iterations`, `--clear-skills`, `--clear-tools`, `--clear-capabilities`, `--clear-labels`, and `--clear-generation`. Use these to unset a previously set value (the REST API and Python client express the same thing by setting the field to JSON `null` or an empty array/object, as appropriate). `--tool` and `--clear-tools` cannot be combined; `--no-tools` takes precedence over `--tool`.

Create and update perform structural validation before writing. Run `pyagent agents validate <name>` afterward to resolve profiles, credentials, prompts, skills, external tools, and the workspace against the current environment.

Run one prompt using the current or a pinned revision:

```bash
pyagent agents run reviewer "Review the current diff"
pyagent agents run reviewer "Review the current diff" --revision 1 --cwd /work
```

Open an interactive terminal TUI with the current or a pinned revision:

```bash
pyagent agents chat reviewer
pyagent agents chat reviewer --revision 1 --cwd /work
```

The definition is resolved once when the TUI starts, so the displayed revision remains pinned for the session. The TUI keeps conversation history in the same local `Agent` instance and uses the definition's resolved workspace for tools, context discovery, and status output. Definition-controlled profile, model, prompt, skills, tool mode, workspace, and iteration limit cannot be overridden with slash commands; update the definition and start a new session to change them. Read-only inspection commands and `/reload_context` remain available, and globally enabled extensions retain their normal lifecycle.

The `pyagent serve` browser UI also has an **Agents** page for creating, editing, validating, deleting, and inspecting revisions. Choose **Run in chat** to open a browser-local conversation pinned to the selected revision, or select any current agent definition from the chat runtime menu. The Tools editor groups MCP tools by server: check **All tools from <server>** to store a server-wide `mcp__<server>__*` allowlist entry, or expand the server and select individual tools for fine-grained access.

Definition fields:

- `profile` — saved model profile; omitted means the configured default.
- `model` — optional model override for that profile.
- `prompt` — installed prompt name under `~/.pyagent/system_prompts/`; omitted means the active system prompt.
- `skills` — user or project skill references loaded into context.
- `tools` — explicit tool allowlist. `null` inherits all enabled tools; an empty list disables tool calling.
- `workspace` — absolute path, or a path relative to the run's `cwd`.
- `max_iterations` — positive integer or `-1` for unlimited iterations.
- `labels` / `capabilities` — orchestration metadata reserved for routing and discovery.
- `generation` — optional generation (sampling) parameters merged over the profile's; see "Generation parameters". Omitted inherits the profile; explicit `null` clears it.

Validation resolves the profile, prompt, skills, tools, workspace, and effective iteration limit without calling the model. Definitions run with workspace-bound tools: relative built-in paths, bash startup, and external-tool subprocesses use the resolved workspace. File tools reject paths that resolve outside it. Bash safety policy still applies, but bash is not a sandbox; omit `bash` from an untrusted agent's allowlist.

Enabled extensions continue to auto-load using the existing global extension lifecycle; per-definition extension selection is not part of this first slice. Extension-provided tools may still be included in a definition's tool allowlist.

This is the local orchestration foundation, not yet a durable deployment scheduler: `/agents/{name}/run` constructs the pinned agent revision for one request. Persistent deployments, sessions, queues, and coordinator delegation can build on these definitions without changing their schema contract.

## Running PyAgent

### Interactive TUI

```bash
pyagent
```

To work interactively with a stored agent definition:

```bash
pyagent agents chat reviewer
pyagent agents chat reviewer --revision 1 --cwd /work
```

Or as a module:

```bash
python -m pyagent
```

Select a saved profile and optionally override its model for the current session:

```bash
pyagent --profile local-qwen
pyagent --profile openai-gpt4 --model gpt-4.1-mini
```

### Single-shot CLI

Run one prompt and exit:

```bash
pyagent --prompt "What files are in the current directory?"
```

Use a profile/model override:

```bash
pyagent --profile openai-gpt4 --prompt "Summarize README.md"
pyagent --profile openai-gpt4 --model gpt-4.1-mini --prompt "Review the current project"
```

Single-shot mode loads layered instruction context just like the TUI.

To include model reasoning in the output, pass `--show-thinking`. In human mode, reasoning is written to stderr and the answer remains on stdout; with `--json`, the final result includes a `thinking` field. Combine it with `--stream` to see reasoning as it arrives (or `thinking_delta` events in NDJSON mode):

```bash
pyagent --profile local-qwen --prompt "Explain this project" --show-thinking
pyagent --profile local-qwen --prompt "Explain this project" --stream --show-thinking --json
```

You can also eager-load specific skills into the startup system prompt with `--skills`. Pass comma-separated scoped skill IDs (`user:<name>` or `project:<name>`). Bare names are accepted and prefer project skills over user skills of the same name:

```bash
pyagent --skills user:code-review,project:testing --prompt "Review this repository's testing strategy"
pyagent --skills code-review --prompt "Use my code-review skill"
```

If any listed skill does not exist, PyAgent exits with an error. The `--skills` flag is currently supported only with `--prompt`.

### Browser-hosted TUI

PyAgent can expose the Textual app in a browser through `textual-serve`:

```bash
pyagent web
```

Optional bind and model/profile overrides:

```bash
pyagent web --host 0.0.0.0 --port 8000
pyagent web --profile local-qwen --model qwen2.5-coder:7b
```

This serves the normal `python -m pyagent` app through a small web server.

### HTTP API server

Install the API extra first:

```bash
pip install pyagent-harness[api]
```

Then start the server:

```bash
pyagent serve
```

Open <http://127.0.0.1:8000/ui/> (or the server root) for the bundled browser UI. The first release includes:

- streaming chat with visible tool calls/results and a Stop control
- per-conversation profile, model, working-directory, skill, generation override, and debug controls
- browser-local conversation history stored in IndexedDB, with a local-storage fallback
- opt-in server checkpoint browsing/import and explicit saved-checkpoint continuation (`PYAGENT_SESSION_API=on`)
- profile creation, editing, deletion, default selection, and endpoint model discovery with dropdown selection
- key/value editors for profile headers, HTTP transport options, generation parameters, and MCP environment/header mappings
- a resource manager for uploading, installing, enabling/disabling, and deleting tools, skills, prompts, and extensions, with prompt preview and activation
- an MCP server manager for adding stdio/Streamable HTTP servers, editing, testing connections, enabling/disabling, deleting, and inspecting exposed tools
- a versioned agent editor with resource selection, validation, revision history, and **Run in chat**
- ad hoc and stored-agent conversations using the same streaming transcript and Stop control
- secret-preserving profile updates: blank credentials preserve existing values, while explicit clear controls send `null`

Header values are edited as plain strings. Generation parameters and HTTP transport options use JSON values, so numbers, booleans, arrays, and nested objects such as `stop` and `extra` round-trip without being flattened into strings. Add/remove rows as needed; empty rows are ignored, while duplicate names and invalid JSON are reported before saving.

On **Profiles** and **Agents**, choose **Discover models** beside the model field to load an endpoint's models into a dropdown. The Profiles page uses the saved connection settings (save a new profile before discovering); the Agents page uses the selected profile, or the effective default profile when inheriting. Discovery preserves your current model selection. Agents can choose **Use profile model** to clear an override, and **Enter a model manually** remains available for models not listed by the endpoint. If discovery fails or returns no models, you can still enter a model name manually.

The compiled UI ships inside the Python wheel; Node is not needed to run it. Frontend contributors can run a development server separately:

```bash
# terminal 1
pyagent serve

# terminal 2
cd web
npm install
npm run dev
```

Vite proxies API requests to `http://127.0.0.1:8000`. Production assets are generated with `npm run build` into `pyagent/webui/dist/` and must be rebuilt when frontend sources change.

> **Security:** `pyagent serve` is intended for trusted localhost use by default. It does not provide workspace-root confinement for arbitrary API runs or a security boundary around every executable tool/extension. Set `PYAGENT_SERVER_API_KEY` to require a shared bearer token for API access, but treat that as a lightweight access gate rather than multi-user authentication: it adds no user identity, authorization scopes, TLS, or rate limiting. Do not expose the server to an untrusted network or users without an appropriate TLS/reverse-proxy deployment.

Optional bind overrides:

```bash
pyagent serve --host 0.0.0.0 --port 8000
```

### Optional API key

Set `PYAGENT_SERVER_API_KEY` to a non-empty value to require authentication:

```bash
PYAGENT_SERVER_API_KEY='choose-a-long-random-secret' pyagent serve
```

When the variable is unset or empty, authentication is disabled and existing behavior is unchanged. When it is set, every API request except the explicitly public paths below must include:

```text
Authorization: Bearer <the configured value>
```

Public paths are:

- `/`, `/ui`, `/ui/`, and other `/ui/...` browser-shell/static-asset paths
- `/health`
- `/docs`, `/docs/oauth2-redirect`, `/redoc`, and `/openapi.json`

The browser UI prompts for the key and keeps it in memory only; reloading the page clears it. All other routes, including `/version` and every data/action endpoint, are protected by default. API keys are never accepted as query parameters.

This server key authenticates the calling service to PyAgent; it does not identify an end user to an MCP server. For per-user MCP identity, use the separate `mcp_auth` request field described under [Per-run MCP authentication](#per-run-mcp-authentication-http).

```bash
curl http://127.0.0.1:8000/version \
  -H "Authorization: Bearer $PYAGENT_SERVER_API_KEY"

curl -N -X POST http://127.0.0.1:8000/run/stream \
  -H "Authorization: Bearer $PYAGENT_SERVER_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"message": "Summarize README.md", "profile": "local-qwen", "cwd": "."}'
```

Endpoints:

- `GET /` / `GET /ui/` — redirect to or serve the bundled browser UI; `/ui/assets/*` serves compiled static assets
- `GET /health` — basic health check
- `GET /version` — installed PyAgent package version
- `GET /profiles` / `POST /profiles` — list or create model profiles
- `GET /profiles/{name}` / `PUT /profiles/{name}` / `DELETE /profiles/{name}` — inspect, partially update, or remove a profile
- `POST /profiles/{name}/default` — make a profile the stored default
- `GET /profiles/{name}/models` — list models reported by a profile's endpoint
- `POST /run` — run a single non-streaming agent turn
- `POST /run/stream` — stream an agent turn as Server-Sent Events (SSE)
- `GET /agents` / `POST /agents` — list or create versioned agent definitions
- `GET /agents/{name}?revision=<n>` / `GET /agents/{name}/revisions` — read or list definition revisions
- `PUT /agents/{name}` / `DELETE /agents/{name}` — create a new revision or remove a definition
- `POST /agents/{name}/validate?revision=<n>&cwd=<path>` — resolve and validate a definition
- `POST /agents/{name}/run` — run one non-streaming turn using a current or pinned definition revision
- `POST /agents/{name}/run/stream` — stream a turn using a current or pinned definition revision
- `GET /prompts` — list installed reusable system prompts
- `POST /prompts/install` — install a prompt from a multipart file upload (`file`) or JSON HTTP(S) URL (`{"url": "..."}`)
- `GET /prompts/{name}` — read an installed prompt
- `POST /prompts/{name}/use` — copy an installed prompt to the active system prompt path
- `DELETE /prompts/{name}` — remove an installed prompt
- `GET /skills?cwd=/path/to/project` — list user and project skills discoverable from a cwd
- `POST /skills/install` — install a user skill from a multipart file upload (`file`, a `SKILL.md`) or JSON HTTP(S) URL; the skill is installed as `~/.pyagent/skills/<name>/SKILL.md`
- `DELETE /skills/{name}` — remove a user-managed skill
- `GET /tools` — list tool configuration, built-ins, installed tool files, discovered external tools, broken tools, disabled tools, name collisions, and MCP tools (`mcp` key)
- `POST /tools/install` — install a user tool from a multipart file upload (`file`) or JSON HTTP(S) URL
- `POST /tools/new` — scaffold a starter user tool (`{"name": "my_tool"}`)
- `GET /tools/{name}/path` — locate an enabled or disabled user tool script
- `POST /tools/{name}/enable` / `POST /tools/{name}/disable` — move a user tool in or out of `tools/disabled/`
- `DELETE /tools/{name}` — remove a user-managed tool
- `GET /mcp` — list MCP servers with redacted configuration and live connection status/tool counts
- `POST /mcp` — add an MCP server (provide `command` for stdio or `url` for Streamable HTTP)
- `GET /mcp/{name}` — show one server's redacted configuration and status
- `PUT /mcp/{name}` — update a server; omitted fields are preserved, explicit `null` clears, `env`/`headers` replace the mapping; `********` placeholders and a masked URL echoed from `GET` preserve stored secrets
- `DELETE /mcp/{name}` — remove a server from `~/.pyagent/mcp.json`
- `POST /mcp/{name}/enable` / `POST /mcp/{name}/disable` — toggle a server
- `POST /mcp/{name}/test` — connect now and report latency and exposed tools
- `GET /extensions` — list enabled and disabled extensions on disk
- `POST /extensions/install` — upload a single `.py` extension or zipped package, install a direct `.py`/`.zip` URL, or clone an HTTP(S) Git repository URL
- `POST /extensions/new` — scaffold an extension (`{"name": "demo"}`) or install one from a GitHub URL (`{"name": "demo", "url": "..."}`)
- `POST /extensions/{name}/enable` / `POST /extensions/{name}/disable` — move an extension in or out of `extensions/disabled/`
- `DELETE /extensions/{name}` — remove an extension from disk

Install endpoints intentionally accept uploaded files or HTTP(S) URLs, not arbitrary server-local source paths. Extension uploads accept a single `.py` file or a `.zip` containing one package root with `__init__.py`; archive paths and expansion size are checked before installation. Git repository installs require an explicit extension name. `GET /tools` performs the same external-tool discovery used by PyAgent, so user tool scripts may be run with `uv run <script> describe`.

Example request:

```bash
curl -X POST http://127.0.0.1:8000/run \
  -H 'Content-Type: application/json' \
  -d '{
    "message": "Summarize README.md",
    "messages": [
      {"role": "user", "content": "We already discussed installation."}
    ],
    "profile": "local-qwen",
    "model": "qwen2.5-coder:7b",
    "cwd": ".",
    "skills": ["code-review"]
  }'
```

Example response:

```json
{
  "response": "...",
  "thinking": "",
  "profile": "local-qwen",
  "provider": "ollama",
  "api_mode": "chat_completions",
  "model": "qwen2.5-coder:7b",
  "context_files": ["~/.pyagent/AGENTS.md", "AGENTS.md"]
}
```

The API uses the same profile selection, model override, context loading, and optional skill validation as single-shot CLI mode. Skills may be scoped IDs such as `user:code-review` or `project:review`; unscoped names prefer project skills over user skills of the same name. The API also accepts eager-loading only — model-driven activation is the default when no skills are requested. You may pass prior conversation history in the optional `messages` field on `POST /run`; PyAgent preserves its own active system prompt and ignores incoming `system` messages so runtime instructions cannot be overridden by API callers.

If FastAPI or Uvicorn are missing, `pyagent serve` exits with a clear error. If an agent turn yields an internal error event, `POST /run` returns an HTTP error instead of an empty successful response.

### Streaming API

`POST /run/stream` accepts the same JSON body as `POST /run` and returns `text/event-stream`. Use `curl -N` to prevent output buffering:

```bash
curl -N -X POST http://127.0.0.1:8000/run/stream \
  -H 'Accept: text/event-stream' \
  -H 'Content-Type: application/json' \
  -d '{
    "message": "Summarize README.md",
    "profile": "local-qwen",
    "cwd": "."
  }'
```

Stored agent definitions use the same event contract:

```bash
curl -N -X POST http://127.0.0.1:8000/agents/reviewer/run/stream \
  -H 'Accept: text/event-stream' \
  -H 'Content-Type: application/json' \
  -d '{"message": "Review the current changes", "revision": 1}'
```

Each JSON event includes `schema_version`, `run_id`, a monotonically increasing `sequence`, `timestamp`, and `type`. Event types are:

- `start` — selected profile/provider/API mode/model and loaded context; stored-agent streams also include `agent` and `revision`
- `assistant_start` — assistant processing has started
- `thinking_delta` — incremental reasoning text in `delta` (when the profile enables thinking and the provider exposes it)
- `content_delta` — incremental response text in `delta`
- `tool_call` — tool name, arguments, and `tool_call_id`
- `tool_result` — result, `tool_call_id`, and `is_error`
- `debug` — internal agent diagnostics, only with `?include_debug=true`
- `done` — successful terminal event containing the final `response`, accumulated `thinking`, updated `messages`, and run metadata
- `error` — unsuccessful terminal event containing `code` and `message`

Idle connections receive SSE heartbeat comments. Request/configuration failures discovered before streaming starts retain normal HTTP error statuses. After SSE headers are sent, model and agent failures are represented by a terminal `error` event while the HTTP status remains `200`. Exactly one `done` or `error` event terminates a normally connected stream.

Closing the HTTP connection signals cancellation and closes the agent after the current blocking model or tool operation yields. There is not yet a persistent run registry or a separate cancellation endpoint.

### Profile API examples

List the configured profiles:

```bash
curl http://127.0.0.1:8000/profiles
```

The response includes the profile-file path, the stored default, and the effective default. `PYAGENT_PROFILE`, when set, takes precedence over the stored default and is reported through `effective_default_profile` and `default_overridden_by_env`.

Create a profile:

```bash
curl -X POST http://127.0.0.1:8000/profiles \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "openai-mini",
    "provider": "openai",
    "api_mode": "responses",
    "model": "gpt-4.1-mini",
    "api_key_env": "OPENAI_API_KEY",
    "make_default": false
  }'
```

`name`, `provider`, and `model` are required. `base_url` defaults from the provider, `api_mode` defaults to `chat_completions`, and `thinking` defaults to `off`. Creation returns `409` if the name already exists. Profiles may contain either `api_key` or `api_key_env`, but environment-variable references are recommended. A profile may also carry an optional `generation` object (sampling parameters); see "Generation parameters".

Updates have partial-update semantics: omitted fields are preserved, `api_key: null` and `api_key_env: null` clear those credential settings, and empty `headers` or `httpx_kwargs` objects clear those complete mappings. The `generation` field merges per key instead of replacing wholesale: `{"seed": null}` deletes one key, `{"extra": {}}` clears only the `extra` sub-object, and `{}` or `null` clears the whole stored `generation` object.

```bash
curl -X PUT http://127.0.0.1:8000/profiles/openai-mini \
  -H 'Content-Type: application/json' \
  -d '{"model": "gpt-4.1", "api_key_env": "OPENAI_API_KEY"}'

curl -X POST http://127.0.0.1:8000/profiles/openai-mini/default
curl http://127.0.0.1:8000/profiles/openai-mini/models
```

Profile responses never return inline API keys. They expose `has_inline_api_key` instead, omit sensitive header values, list their names in `redacted_headers`, and redact sensitive nested `httpx_kwargs` values. Supplying `headers` or `httpx_kwargs` during an update replaces that entire mapping, so omit those fields to preserve redacted settings.

The only remaining profile cannot be removed. The stored default also cannot be removed until another profile is selected as default; both conflicts return `409`. Setting the stored default does not override `PYAGENT_PROFILE` in the server environment.

### Agent-definition API examples

Create a structurally valid definition:

```bash
curl -X POST http://127.0.0.1:8000/agents \
  -H 'Content-Type: application/json' \
  -d '{
    "name": "reviewer",
    "description": "Reviews Python changes",
    "profile": "hf-inference-providers",
    "model": null,
    "prompt": "reviewer.md",
    "skills": ["user:code-review"],
    "tools": ["read_file", "find_files", "search_text"],
    "workspace": "/work/project-a",
    "max_iterations": 5,
    "labels": {"team": "engineering"},
    "capabilities": ["code-review"]
  }'
```

Creation validates the definition's structure but does not require every referenced resource to be available. Resolve it against the server's current profiles, credentials, prompts, skills, tools (including enabled extension tool directories), and filesystem before deployment or execution:

```bash
curl -X POST \
  'http://127.0.0.1:8000/agents/reviewer/validate?revision=1&cwd=/work'
```

Validation returns `valid`, `errors`, `warnings`, and a `resolved` object containing the effective profile/model, prompt path, skill IDs, tool names, workspace, and iteration limit. It does not call the model.

Update only selected fields and create a new immutable revision:

```bash
curl -X PUT http://127.0.0.1:8000/agents/reviewer \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "google/gemma-4-31B-it:fastest",
    "tools": ["read_file", "search_text"]
  }'
```

`PUT /agents/{name}` has partial-update semantics: omitted fields are preserved, supplied arrays and objects replace their entire values, and JSON `null` restores inheritance for optional fields such as `profile`, `model`, `prompt`, `workspace`, and `max_iterations`. An empty `tools` array disables tool calling; `tools: null` inherits all tools enabled by server configuration. The name and stored revision metadata cannot be updated.

Run the current or a pinned revision. History is caller-managed by default; opt-in `resume_from_run_id` loads a saved checkpoint instead (see "API and browser resumption"):

```bash
curl -X POST http://127.0.0.1:8000/agents/reviewer/run \
  -H 'Content-Type: application/json' \
  -d '{
    "message": "Review the current changes",
    "messages": [
      {"role": "user", "content": "Focus on correctness."},
      {"role": "assistant", "content": "Understood."}
    ],
    "revision": 1,
    "cwd": "/work"
  }'
```

Example response:

```json
{
  "agent": "reviewer",
  "revision": 1,
  "response": "...",
  "profile": "hf-inference-providers",
  "provider": "openai_compatible",
  "api_mode": "chat_completions",
  "model": "google/gemma-4-31B-it:fastest",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "Focus on correctness."},
    {"role": "assistant", "content": "Understood."},
    {"role": "user", "content": "Review the current changes"},
    {"role": "assistant", "content": "..."}
  ],
  "context_files": ["~/.pyagent/AGENTS.md", "AGENTS.md"]
}
```

`revision` belongs in the run request body; validation and definition lookup accept it as a query parameter. Incoming `system` history is ignored. Deleting an agent definition also deletes its local revision history.

Agent-definition endpoints return `404` for missing definitions or revisions, `409` when creation conflicts with an existing name, and `400` for invalid create/update/run configuration or message history. Request-schema errors return FastAPI's `422`. A validation result with unresolved resources is a successful `200` response with `valid: false`; model-stream failures during `/agents/{name}/run` return `502`, while a run that ends without a final assistant response returns `500`.

Resource install examples:

```bash
# Upload a local prompt file
curl -X POST http://127.0.0.1:8000/prompts/install \
  -F file=@./coder.md

# Install a skill from a URL
curl -X POST http://127.0.0.1:8000/skills/install \
  -H 'Content-Type: application/json' \
  -d '{"url": "https://example.com/skills/review/SKILL.md"}'

# Scaffold a user tool
curl -X POST http://127.0.0.1:8000/tools/new \
  -H 'Content-Type: application/json' \
  -d '{"name": "my_tool"}'
```

### Python API client

PyAgent ships with a small synchronous HTTP client for the API. It uses the Python standard library, so the client does not require the server-side `api` extra just to make requests.

```python
from pyagent.client import PyAgentClient

client = PyAgentClient("http://127.0.0.1:8000")

# When the server was started with PYAGENT_SERVER_API_KEY, pass the key
# explicitly (the client does not read that environment variable implicitly):
# import os
# client = PyAgentClient(
#     "http://127.0.0.1:8000",
#     api_key=os.environ["PYAGENT_SERVER_API_KEY"],
# )

print(client.health())

profiles = client.list_profiles()
print(profiles["default_profile"])

client.create_profile({
    "name": "openai-mini",
    "provider": "openai",
    "api_mode": "responses",
    "model": "gpt-4.1-mini",
    "api_key_env": "OPENAI_API_KEY",
})
client.update_profile("openai-mini", {"model": "gpt-4.1"})
print(client.list_profile_models("openai-mini"))

result = client.run(
    "Summarize README.md",
    messages=[{"role": "user", "content": "We already discussed installation."}],
    profile="local-qwen",
    model="qwen2.5-coder:7b",
    cwd=".",
    skills=["code-review"],
    # Optional per-run MCP HTTP headers for server-to-server callers:
    # mcp_auth={"unifi": {"headers": {"Authorization": "Bearer <user token>"}}},
)

print(result.response)
print(result.thinking)  # reasoning text, when enabled and exposed
print(result.profile, result.provider, result.api_mode, result.model)
print(result.context_files)

for event in client.stream_run(
    "Summarize README.md",
    profile="local-qwen",
):
    if event["type"] == "thinking_delta":
        print(event["delta"], end="", flush=True)
    elif event["type"] == "content_delta":
        print(event["delta"], end="", flush=True)
    elif event["type"] == "error":
        raise RuntimeError(event["message"])
```

`stream_run()` and `stream_agent()` return iterators of decoded SSE event dictionaries. HTTP and transport failures raise `PyAgentClientError`; terminal `error` events from an established stream are yielded so callers can display or handle them. Closing the iterator early closes the HTTP response.

Manage and run reusable agent definitions with the same client:

```python
from pyagent.client import AgentRunResponse, PyAgentClient

client = PyAgentClient("http://127.0.0.1:8000")

created = client.create_agent({
    "name": "researcher",
    "description": "Researches current information",
    "profile": "hf-inference-providers",
    "tools": ["searxng"],
    "workspace": ".",
    "max_iterations": 5,
    "labels": {"team": "research"},
    "capabilities": ["web-search"],
})
print(created["name"], created["revision"])

validation = client.validate_agent("researcher", cwd="/work/project-a")
if not validation["valid"]:
    raise RuntimeError(validation["errors"])

# Changes are partial and create a new revision. None is encoded as JSON null,
# so this clears an existing model override and inherits the profile's model.
updated = client.update_agent("researcher", {"model": None, "max_iterations": 7})
print(updated["revision"])

result: AgentRunResponse = client.run_agent(
    "researcher",
    "Find the official Textual documentation URL.",
    messages=[],
    revision=updated["revision"],
    cwd="/work/project-a",
)
print(result.agent, result.revision, result.response)
```

Agent-definition management methods return decoded dictionaries. `run_agent()` returns `AgentRunResponse`, which includes all `RunResponse` fields plus `agent` and `revision`. Pass `RunResponse.messages` or `AgentRunResponse.messages` back through `messages` to continue caller-managed history. `update_agent()` sends the supplied change dictionary unchanged: omitted keys are preserved by the server, `None` clears optional scalar overrides, and arrays/objects replace their complete stored values.

Client details:

- `PyAgentClient.health()` returns the decoded `/health` JSON payload.
- `PyAgentClient(..., api_key="...")` sends `Authorization: Bearer ...` on JSON, SSE, and multipart requests. It takes precedence over an `Authorization` value in `headers`; omit `api_key` when server authentication is disabled.
- `run()`, `stream_run()`, `run_agent()`, `stream_agent()`, and `validate_agent()` accept an explicit `mcp_auth={"server": {"headers": {...}}}` mapping for per-run MCP HTTP credentials. It is separate from the PyAgent server `api_key`, is sent only for that request, and must be supplied again for resumed runs.
- `PyAgentClient.is_healthy()` returns `True` or `False` without raising on connection failures.
- `PyAgentClient.version()` returns the decoded `/version` JSON payload.
- `PyAgentClient.run(...)` returns a typed `RunResponse` object; `stream_run(...)` yields decoded SSE events.
- Profile helpers include `list_profiles()`, `show_profile()`, `create_profile()`, `update_profile()`, `set_default_profile()`, `remove_profile()`, and `list_profile_models()`.
- Agent-definition helpers include `list_agents()`, `create_agent()`, `show_agent()`, `list_agent_revisions()`, `update_agent()`, `validate_agent()`, `remove_agent()`, `run_agent()`, and `stream_agent()`; `run_agent()` returns a typed `AgentRunResponse`.
- Management helpers are available for prompts, skills, tools, and extensions, including `list_prompts()`, `install_prompt(url=... | file_path=...)`, `show_prompt()`, `use_prompt()`, `remove_prompt()`, `list_skills()`, `install_skill(...)`, `remove_skill()`, `list_tools()`, `install_tool(...)`, `new_tool()`, `tool_path()`, `enable_tool()`, `disable_tool()`, `remove_tool()`, `list_mcp_servers()`, `get_mcp_server(...)`, `add_mcp_server(...)`, `update_mcp_server(...)`, `delete_mcp_server(...)`, `set_mcp_server_enabled(...)`, `test_mcp_server(...)`, `list_extensions()`, `install_extension(url=... | file_path=...)`, `new_extension()`, `enable_extension()`, `disable_extension()`, and `remove_extension()`.
- `PyAgentClientError` is raised for HTTP errors, invalid JSON responses, connection failures, upload-file read failures, and timeouts.
- The default base URL is `http://127.0.0.1:8000`.

## Scripting the CLI

Every subcommand is designed to be usable from shell scripts and CI jobs. Two
things make that possible: a stable exit code and a documented JSON envelope.

### Exit codes

| Code | Meaning |
|------|---------|
| `0`  | Success |
| `1`  | Runtime failure (agent error, I/O, upstream API, missing resource) |
| `2`  | Usage/validation error (bad arguments, invalid definition, bad profile) |
| `130` | Interrupted (Ctrl-C) |

### `--json` envelope

Every command accepts `--json` (before or after the subcommand) and prints a
single JSON envelope on stdout:

```json
{"ok": true, "command": "profiles.list", "data": {...}}
```

On failure the envelope carries either an `error` object, or a `data` payload
with details when the command ran but reported failure (for example
`agents validate` on an invalid definition):

```json
{"ok": false, "command": "prompts.show", "error": {"code": "not_found", "message": "..."}}
```

`ok` is `true` if and only if the process exit code is `0`. `error.code` is a
stable snake_case identifier; `error.message` is human-readable and may
change between releases. Human-readable output and errors stay on their
respective streams: results on stdout, diagnostics on stderr. Long-running
commands (`serve`, `web`) do not emit the envelope.

```bash
pyagent agents validate reviewer --json | jq -e '.data.valid' >/dev/null \
  && echo "definition OK" || echo "definition invalid"
```

### Streaming

Single-shot runs also support `--stream`. In human mode, assistant tokens are
printed as they arrive. With `--json --stream`, the command prints newline-delimited
JSON events (`thinking_delta` when `--show-thinking` is set, `content_delta`,
`assistant_done`, `tool_call`, `tool_result`, `compaction`, and a terminal
`done` event carrying the same summary object a non-streaming `--json` run
would print). On failure the stream ends with an `error` event followed by a
terminal `{"ok": false, ...}` envelope:

```bash
pyagent --profile my-model --prompt "Summarize README.md" --stream --json \
  | jq -c 'select(.event.type == "content_delta") | .event.delta'
```

Add `--with-messages` to include the full message history in the final
summary payload. Reasoning is never added to that history.

## Instructions, skills, and project context

PyAgent layers always-on instruction files into the active system prompt and discovers [Agent Skills](https://agentskills.io) for on-demand use.

Loaded first, as user-global context:

- `~/.pyagent/AGENTS.md`

Loaded next, from the current project:

- `AGENTS.md`

### Agent Skills

Agent Skills are a lightweight open standard: a skill is a **directory** containing a `SKILL.md` file with YAML frontmatter (`name`, `description`; optionally `license`, `compatibility`, `metadata`, `allowed-tools`) followed by Markdown instructions, plus optional `scripts/`, `references/`, and `assets/` directories.

PyAgent discovers skills from these locations (earlier locations win within a scope):

| Scope | Roots |
| --- | --- |
| User | `~/.pyagent/skills/<name>/SKILL.md`, `~/.agents/skills/<name>/SKILL.md` |
| Project | `<project>/.pyagent/skills/<name>/SKILL.md`, `<project>/.agents/skills/<name>/SKILL.md`, `<project>/skills/<name>/SKILL.md` |

Project skills take precedence over user skills of the same name for unqualified references; scoped IDs (`user:<name>`, `project:<name>`) always address a specific skill. The legacy flat `*.md` / `*.skill` files are no longer discovered — migrate them into `<name>/SKILL.md` directories with frontmatter.

Skills load in three tiers:

1. **Catalog** — the system prompt carries an `<available_skills>` block with each skill's `name`, `description`, and `location` (~50–100 tokens per skill). Nothing else is loaded. The catalog is omitted entirely when no skills are available.
2. **Activation** — when a task matches a skill's description, the model calls the built-in `activate_skill` tool with the skill's name. The full `SKILL.md` body is injected wrapped in `<skill_content>` tags, along with the skill directory path and a listing of bundled files (listed, never pre-read). Re-activating the same skill in a session returns a short reminder instead of duplicating the instructions.
3. **Resources** — the model reads scripts/references/assets with its file tools only when the skill's instructions call for them. Relative paths inside a skill resolve against the skill directory.

Skill contents injected via `activate_skill` are exempt from context compaction (pruning and summarization), so skill instructions survive long sessions. Activations are recorded in run metadata (`skills_activated`).

**Project skills are auto-trusted** for the current workspace: no confirmation is asked before they go in the catalog or get activated, so review skills from untrusted repositories before working in them. `/skills list` flags project skills accordingly.

You can also eager-load a skill into the system prompt for the whole session: `/skills load <id>` in the TUI, `--skills` in single-shot CLI mode, the `skills` field in API requests, or `skills` in agent definitions. Eager loading is best for skills every session needs; model activation is the default for everything else.

Use `/context` in the TUI to inspect loaded instruction sources and context size. Use `/skills list` to inspect available skills (including project auto-trust flags and parse diagnostics). Use `/reload_context` to rescan `AGENTS.md` files and eagerly loaded skills.

## Custom system prompt

PyAgent stores the base system prompt in a text file. By default:

```text
~/.pyagent/system_prompt.txt
```

On first run, PyAgent creates the file automatically if it does not already exist.

Override the location with:

```bash
export PYAGENT_SYSTEM_PROMPT_PATH="$HOME/.config/pyagent/my_prompt.txt"
pyagent
```

Or edit the default file directly:

```bash
mkdir -p ~/.pyagent
$EDITOR ~/.pyagent/system_prompt.txt
```

Manage reusable system prompts from the CLI with the plural `prompts` subcommand:

```bash
pyagent prompts install ./coder.md
pyagent prompts list
pyagent prompts show coder.md
pyagent prompts use coder.md
pyagent prompts remove coder.md
```

Installed prompt files live under `~/.pyagent/system_prompts/`. `pyagent prompts use <name>` copies the selected prompt to the active system prompt path (`~/.pyagent/system_prompt.txt` by default, or `PYAGENT_SYSTEM_PROMPT_PATH` when set) and leaves the installed copy in place.

The **Resources → Prompts** tab in `pyagent serve` provides the same operations: install from a URL or upload a `.txt`/`.md` file, preview the content, **Use** it to replace the active system prompt, or delete it. Installing a prompt does not activate it.

Notes:

- `/prompt` shows the currently active system prompt in the TUI.
- The system prompt is loaded when the conversation is initialized or reset. After editing or switching it, use `/clear` to start a fresh conversation with the updated prompt.
- User and project instruction files are layered onto the base system prompt automatically.

## Tools

PyAgent has three tool layers:

1. **Built-in tools** shipped with the package.
2. **External user tools** under `~/.pyagent/tools/`.
3. **MCP tools** provided by MCP servers configured in `~/.pyagent/mcp.json` — see [MCP servers](#mcp-servers).

Built-in tools include:

- `bash`
- `list_files`
- `find_files`
- `search_text`
- `read_file`
- `write_file`
- `append_file`
- `edit_file`

Built-in tool behavior notes:

- `search_text` matches literally and case-insensitively (it is not a regex search), returns at most `max_results` matching lines in total, and skips hidden files and directories. It uses ripgrep when available (which also honors `.gitignore`); otherwise a built-in fallback with the same literal matching semantics is used. Passing a single file as `path` searches that file directly. When more matches exist beyond the cap, a trailing marker notes it.
- `read_file` output is capped (~12,000 characters). When the cap is hit, the output ends with a marker naming the `start_line` to continue from, and long outputs from any tool keep both the beginning and the end of the output (the middle is elided).
- `list_files` and `find_files` skip hidden files/directories and common noise directories (`node_modules`, `__pycache__`, `venv`), and note when output was truncated by the result limit.
- `write_file` and `edit_file` write atomically (temporary file + rename), so an interrupted write never leaves a truncated file.
- Tool-call arguments are lightly coerced to the declared schema types (e.g. `"5"` → `5` for integer parameters; JSON strings parsed for array/object parameters). Files that fail validation return a clear error instead of failing inside the tool.
- `bash` timeouts above `PYAGENT_BASH_TIMEOUT_MAX` are clamped (default `600`).

Tool calling is enabled by default. Disable all model tool calling for a session with:

```bash
export PYAGENT_TOOLS_ENABLED=false
```

Disable the built-in tool set while still allowing externally installed tools with:

```bash
export PYAGENT_BUILTIN_TOOLS_ENABLED=false
export PYAGENT_USER_TOOLS_ENABLED=true
```

Disable external user-tool discovery while keeping built-ins available with:

```bash
export PYAGENT_USER_TOOLS_ENABLED=false
```

Disable only the bash tool with:

```bash
export PYAGENT_BASH_ENABLED=false
```

When `PYAGENT_TOOLS_ENABLED=false`, PyAgent does not advertise tools to the model and adds a system instruction telling it not to call tools. When `PYAGENT_BUILTIN_TOOLS_ENABLED=false`, built-ins are omitted from the registry; external tools remain available if `PYAGENT_USER_TOOLS_ENABLED=true`.


### External user tools

User tools live under:

```text
~/.pyagent/tools/
```

Each user tool is a standalone Python file run through [`uv`](https://docs.astral.sh/uv/). Dependencies are declared inline using PEP 723 and installed into an isolated environment on first invocation, so adding a tool does not bloat the core PyAgent install. Miraculous, really.

Every user tool must implement two CLI subcommands:

- `<runner> run <script> describe` — print a JSON manifest with `name`, `description`, `parameters`, and optional `version`.
- `<runner> run <script> invoke --args <json>` — read JSON arguments passed inline as `<json>`, print the result to stdout, and exit non-zero with stderr on failure.

By default, `<runner>` is `uv`. Override it with `PYAGENT_TOOL_RUNNER` if needed.

Scaffold a new tool from inside the TUI:

```text
/tools new <name>
```

Or install an existing tool from the CLI:

```bash
pyagent tools install ./my_tool.py
pyagent tools install https://example.com/my_tool.py --name my_tool.py
```

Then reload tools in the TUI:

```text
/tools reload
```

### User tool skeleton

```python
#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["click"]
# ///
import json

import click


@click.group()
def cli():
    pass


@cli.command()
def describe():
    click.echo(json.dumps({
        "name": "my_tool",
        "description": "What this tool does — sent verbatim to the model.",
        "parameters": {
            "type": "object",
            "properties": {"input": {"type": "string"}},
            "required": ["input"],
        },
        "version": "1",
    }))


@cli.command()
@click.option("--args", "args_json", required=True, help="Stringified JSON object containing the tool arguments.")
def invoke(args_json):
    args = json.loads(args_json)
    click.echo(my_logic(**args))


if __name__ == "__main__":
    cli()
```

A complete reference tool lives at [`examples/tools/search_hf_datasets.py`](examples/tools/search_hf_datasets.py). Install it with:

```bash
pyagent tools install examples/tools/search_hf_datasets.py
```

Then run `/tools reload` in PyAgent. UV installs `huggingface_hub` and `datasets` for that script on first invocation.

### External tool lifecycle

- New or changed scripts: `/tools reload` rescans the directory and rebuilds the registry.
- Schema cache: stored at `~/.pyagent/tools/.cache/manifests.json`, keyed by path, mtime, and size.
- Disable a tool: `/tools disable <name>` or `pyagent tools disable <tool_file>` moves it to `~/.pyagent/tools/disabled/`.
- Re-enable a tool: `/tools enable <name>` or `pyagent tools enable <tool_file>`.
- Locate a script: `/tools open <name>` prints its absolute path.
- Name collisions: precedence is built-in > external > MCP. `/tools` reports collisions from any layer. If `PYAGENT_BUILTIN_TOOLS_ENABLED=false`, built-in names are no longer reserved.
- Broken scripts: timeout, non-zero `describe`, and malformed JSON are listed under "Broken external tools" and skipped.
- Missing `uv`: external tools are disabled at startup with a clear banner; built-ins still work unless `PYAGENT_BUILTIN_TOOLS_ENABLED=false`.

### Trust boundary

`~/.pyagent/tools/` is user-owned. PyAgent enforces wall-clock timeouts but does not otherwise sandbox these scripts. Treat any tool you install there as code you have chosen to run.

## MCP servers

PyAgent can connect to [Model Context Protocol](https://modelcontextprotocol.io) servers and register their tools alongside built-in and external tools. Tools from a server appear to the model as `mcp__<server>__<tool>`.

Two transports are supported:

- **stdio** — PyAgent spawns the server as a subprocess (`command`/`args`).
- **Streamable HTTP** — PyAgent connects to a remote endpoint (`url`) with optional `headers`.

Legacy SSE-only servers are not supported.

Either transport works for servers offered both ways. GitHub, for example, publishes the official [`github/github-mcp-server`](https://github.com/github/github-mcp-server) as a Docker image for stdio and operates a hosted endpoint for Copilot (`https://api.githubcopilot.com/mcp/`, authenticated with a GitHub token); check GitHub's current documentation for exact availability and scopes. The npm package `@modelcontextprotocol/server-github` is deprecated and should not be used.

### Configuring MCP servers

MCP servers are configured in `~/.pyagent/mcp.json` (or `$PYAGENT_USER_DIR/mcp.json`). The format uses the de-facto standard `mcpServers` shape, so snippets from server documentation can usually be pasted in directly:

```json
{
  "version": 1,
  "mcpServers": {
    "github": {
      "command": "docker",
      "args": ["run", "-i", "--rm", "-e", "GITHUB_PERSONAL_ACCESS_TOKEN", "ghcr.io/github/github-mcp-server"],
      "env": {"GITHUB_PERSONAL_ACCESS_TOKEN": "${GITHUB_PERSONAL_ACCESS_TOKEN}"}
    },
    "docs": {
      "url": "https://docs.example.com/mcp",
      "headers": {"Authorization": "Bearer ${DOCS_TOKEN}"},
      "enabled": true
    }
  }
}
```

- `${VAR}` references in `command`, `args`, `env` values, `cwd`, `url`, and `headers` values are expanded from the process environment at load time. An unset variable marks the server as broken (the missing variable is named in the error); values are never silently substituted.
- Keep secrets in the environment, not in the file. API/TUI responses mask `env`/`headers` values and the credentials/query parts of URLs.
- Servers are enabled by default. Set `"enabled": false` to keep the configuration but skip the server.
- HTTP servers may set `"require_per_run_auth": true` to require caller-supplied per-run headers and never use static credentials. When it is `false` or omitted, per-run headers are optional; static credentials are used only when the caller supplies none.
- Configuration is user-global only; PyAgent does **not** auto-load MCP servers from the current working directory.
- Stdio servers inherit a minimal safe environment (`PATH`, `HOME`, …) plus whatever you set in `env`.
- Server stderr is captured to `~/.pyagent/logs/mcp-<name>-<hash>.log` instead of the terminal.

An editable example ships at [`examples/mcp.example.json`](examples/mcp.example.json).

### Per-run MCP authentication (HTTP)

Server-to-server callers can pass a user's HTTP headers with each run instead of sharing the service account configured in `mcp.json`. This is intended for trusted backends such as UNIFI that authenticate the end user themselves:

```json
{
  "version": 1,
  "mcpServers": {
    "unifi": {
      "url": "https://unifi.example.com/mcp",
      "require_per_run_auth": true
    }
  }
}
```

Then include `mcp_auth` in any of the four run request bodies:

```json
{
  "message": "Show my open incidents",
  "mcp_auth": {
    "unifi": {
      "headers": {
        "Authorization": "Bearer <end-user token>"
      }
    }
  }
}
```

The same field is accepted by `/run`, `/run/stream`, `/agents/{name}/run`, `/agents/{name}/run/stream`, and resume requests. Named-agent validation also accepts it in an optional JSON body. Python clients pass it explicitly as `mcp_auth=...`.

Semantics:

- `mcp_auth` keys must name configured, enabled **HTTP** MCP servers. stdio servers cannot use per-run auth.
- Header values are literal, are sent on every MCP HTTP request for that run, and replace same-named static headers case-insensitively. Other static headers remain in effect.
- `require_per_run_auth: true` fails closed when the required server has no per-run headers. Static credentials and static headers are never merged for that server; include every header the server needs in `mcp_auth`. Required-auth server URLs must not embed credentials, query parameters, or fragments.
- With `require_per_run_auth: false` or omitted, per-run headers are optional; static credentials are used only when the caller supplies none. If supplied user credentials are rejected, the run fails rather than retrying as the default account.
- Each run gets its own ephemeral MCP session(s), so tool discovery and permissions can differ per user. Ana may see every tool while Ben sees only a read-only subset. Per-user sessions never enter the process-wide pool used for static credentials.
- The caller controls the token lifetime. PyAgent does not refresh it; an expired token fails subsequent MCP operations.
- Credentials are never intentionally written to run logs, checkpoints, SSE events, API responses, or disk. MCP tool output and errors are redacted for the supplied values before they reach model history or logs.
- The browser UI remains on the static MCP configuration; per-run auth is for server-to-server API callers. Browser runs against a `require_per_run_auth` server will not be able to use that server's tools.

### Managing MCP servers from the CLI

```bash
pyagent mcp list                      # servers and live connection status
pyagent mcp show github               # one server (secrets redacted)
pyagent mcp add github --command docker --arg=run --arg=-i --arg=--rm --arg=-e --arg=GITHUB_PERSONAL_ACCESS_TOKEN --arg=ghcr.io/github/github-mcp-server --env GITHUB_PERSONAL_ACCESS_TOKEN=$GITHUB_PERSONAL_ACCESS_TOKEN
pyagent mcp add docs --url https://docs.example.com/mcp --header "Authorization: Bearer $DOCS_TOKEN"
pyagent mcp add unifi --url https://unifi.example.com/mcp --require-per-run-auth
pyagent mcp add local-only --command python3 --arg ./server.py --disabled
pyagent mcp update github --arg=--verbose --enable   # partial update; unspecified fields keep their values
pyagent mcp test github               # connect now and report latency and tools
pyagent mcp tools                     # list qualified tool names per server
pyagent mcp enable github
pyagent mcp disable github            # keep the config, stop using the server
pyagent mcp remove github
```

`pyagent mcp list --no-connect` shows only the on-disk configuration without connecting to anything. `pyagent mcp update` accepts `--clear-cwd`, `--clear-args`, `--clear-env`, and `--clear-headers` to drop values, `--enable`/`--disable` to flip the server on or off, and `--require-per-run-auth` / `--no-require-per-run-auth` to control whether callers must supply per-run HTTP headers.

### Managing MCP servers from the TUI

```text
/mcp                   # server status and registered MCP tools
/mcp reload            # reconnect and rebuild the tool registry (resets the conversation)
/mcp add github command=docker arg=run arg=-i arg=--rm arg=-e arg=GITHUB_PERSONAL_ACCESS_TOKEN arg=ghcr.io/github/github-mcp-server env.GITHUB_PERSONAL_ACCESS_TOKEN=$GITHUB_PERSONAL_ACCESS_TOKEN
/mcp add docs url=https://docs.example.com/mcp header.Authorization="Bearer $DOCS_TOKEN"
/mcp test github       # connect now and report latency and tools
/mcp enable github
/mcp disable github
/mcp remove github
```

### Managing MCP servers from the browser UI

The **MCP** page in `pyagent serve` lists configured servers with live status,
transport, and tool counts. It supports:

- adding stdio servers (`command`, ordered `args`, `env`, `cwd`) or
  Streamable HTTP servers (`url`, `headers`), with an enable/disable toggle
- editing existing servers, including switching transports
- testing a connection and viewing latency, exposed tools, or the error
- enabling/disabling and deleting servers

Environment and header values may use `${VAR}` references. Existing values are
masked in API responses; leaving a `********` placeholder unchanged preserves
the stored value, while entering a new value replaces it. URL credentials and
query strings are masked the same way.

### How MCP tools behave

- Tool names are namespaced as `mcp__<server>__<tool>` and sanitized to fit model tool-name limits; collisions resolve as built-in > external > MCP, and losers are reported by `/tools`.
- MCP tools use the same registry as built-in tools, so they honor `/tools on|off`, agent-definition tool allowlists (including glob patterns such as `mcp__github__*`), and run logging.
- Tool results are truncated to the shared output budget; non-text content (images, audio, embedded resources) is replaced with short placeholders. Structured tool results are appended as JSON.
- Static-credential connections are pooled per process and reused across requests and agents. Servers using per-run authentication get isolated, ephemeral sessions for each run instead. Unreachable servers are reported in `/tools` and `/mcp` and never prevent PyAgent from starting; `/mcp reload` reconnects them.
- A tool error reported by a server is surfaced to the model as `Error: ...` tool output.
- MCP resources and prompts are not exposed as model-callable constructs yet; tools only.

### MCP trust boundary

An MCP server is arbitrary code (stdio) or an arbitrary remote endpoint (HTTP) running with your user's privileges. Configure only servers you trust. PyAgent passes no credentials beyond what you place in `env`/`headers` (use `${VAR}` indirection) or supply per run through `mcp_auth`, redacts those values in API/TUI output, and cannot sandbox the server itself. Per-run credentials are held in memory for the run and are never intentionally persisted or written to logs.

## Managing user skills, tools, and extensions from the CLI

PyAgent can install, list, and remove user-managed skills and tools under `~/.pyagent/`, and manage the on-disk lifecycle of extensions under `~/.pyagent/extensions/`.

```bash
pyagent prompts list
pyagent prompts install ./coder.md
pyagent prompts install https://example.com/coder.md --name coder.md
pyagent prompts show coder.md
pyagent prompts use coder.md
pyagent prompts remove coder.md

pyagent skills list
pyagent skills install ./review                      # a directory containing SKILL.md
pyagent skills install https://example.com/SKILL.md  # a bare SKILL.md document
pyagent skills remove review

pyagent tools list
pyagent tools install ./my_tool.py
pyagent tools install https://example.com/my_tool.py --name my_tool.py
pyagent tools disable my_tool.py

pyagent mcp list
pyagent mcp add github --command docker --arg=run --arg=-i --arg=--rm --arg=-e --arg=GITHUB_PERSONAL_ACCESS_TOKEN --arg=ghcr.io/github/github-mcp-server --env GITHUB_PERSONAL_ACCESS_TOKEN=$GITHUB_PERSONAL_ACCESS_TOKEN
pyagent mcp test github
pyagent mcp disable github
pyagent mcp remove github
pyagent tools enable my_tool.py
pyagent tools remove my_tool.py
```

Notes:

- Prompts are installed under `~/.pyagent/system_prompts/` and must use `.txt` or `.md`.
- `pyagent prompts use <name>` copies the installed prompt to the active system prompt path; it does not remove the installed copy.
- Skills are [Agent Skills](https://agentskills.io) directories (`SKILL.md` plus optional `scripts/`/`references/`/`assets/`) installed under `~/.pyagent/skills/<name>/`. Install from a local directory, a `SKILL.md` file, or a URL to one; the install directory is named after the skill's frontmatter `name`. Flat single-file `.md` skills are no longer supported — migrate them with `mkdir -p ~/.pyagent/skills/<name> && mv ~/.pyagent/skills/<name>.md ~/.pyagent/skills/<name>/SKILL.md` plus frontmatter (`name`, `description`).
- Tools are installed under `~/.pyagent/tools/` and must use `.py`.
- `pyagent tools disable <tool_file>` moves a tool into `~/.pyagent/tools/disabled/`; `pyagent tools enable <tool_file>` moves it back. Use filenames or paths, with or without `.py`.
- CLI tool enable/disable changes disk state only; restart PyAgent or run `/tools reload` in an active TUI to apply it there.
- Use `--force` with `install` to overwrite an existing file.
- Installed tools are marked executable automatically.

### Managing extensions from the CLI

The `pyagent extensions` subcommands operate on the on-disk lifecycle of extensions — they move extension packages between `~/.pyagent/extensions/` (enabled) and `~/.pyagent/extensions/disabled/` (disabled), or delete them outright. There is no live agent session, so they do not touch the in-memory bus; use the TUI `/extension load` / `/extension unload` commands for that.

```bash
pyagent extensions list                  # show enabled and disabled extensions
pyagent extensions enable <name>         # move an extension out of disabled/ so it auto-loads on next session
pyagent extensions disable <name>        # move an extension into disabled/ so it does NOT auto-load on next session
pyagent extensions remove <name>         # permanently delete an extension (checked in both enabled and disabled/)
pyagent extensions new <name> [url]       # scaffold a new extension or install from a GitHub URL (supports subdirectories)
```

Notes:

- An extension that is **enabled** (in `~/.pyagent/extensions/<name>/`) is auto-loaded on the next session start.
- An extension that is **disabled** (in `~/.pyagent/extensions/disabled/<name>/`) is skipped at startup; its skills and tools are not discovered. Use `enable` to restore it.
- After running `enable`/`disable` from the CLI, a **running** TUI session will not see the change until you run `/extension reload` (or restart). The CLI writes to disk; it does not talk to a live session.
- `enable` only un-disables an extension that was previously `disable`d. If an extension is already enabled, `enable` reports that it was not found in the disabled directory.
- `remove` deletes the extension package or file from disk and cannot be undone. It checks both the enabled and disabled directories.

Recommended user directory layout:

```text
~/.pyagent/
├── profiles.json                    # named model profiles
├── system_prompt.txt                # active base system prompt
├── system_prompts/                  # reusable system prompts (*.txt, *.md)
├── AGENTS.md                        # optional user-global agent instructions
├── agents/                          # versioned reusable agent definitions
│   └── .revisions/                  # immutable historical definition revisions
├── skills/                          # user-global skills (<name>/SKILL.md directories)
└── tools/                           # user tools, one UV script per tool
    ├── <my_tool>.py
    ├── disabled/                    # listed in /tools but not registered
    └── .cache/manifests.json        # automatic schema cache
```

## TUI reference

### Runtime slash commands

- `/clear` — clear the conversation
- `/sessions` / `/sessions show <run-id>` — list saved checkpoints or inspect their ancestry
- `/resume <run-id> [--confirm]` — restore a completed saved checkpoint between runs
- `/help` — show command help
- `/tools` — show tool status, built-ins, external tools, and broken/disabled scripts
- `/tools on` — enable model tool calling for the current session
- `/tools off` — disable model tool calling for the current session
- `/tools reload` — rescan `~/.pyagent/tools/` and rebuild the tool registry; also available as `/reload_tools`
- `/tools new <name>` — scaffold a starter UV-script tool at `~/.pyagent/tools/<name>.py`
- `/tools enable <name>` — move a script out of `~/.pyagent/tools/disabled/`
- `/tools disable <name>` — move a script into `~/.pyagent/tools/disabled/`
- `/tools open <name>` — print the absolute path to a tool script
- `/mcp` — show MCP servers, their status, and registered MCP tools
- `/mcp reload` — reconnect MCP servers and rebuild the tool registry
- `/mcp add <name> command=<cmd> [arg=...] | url=<url>` — add an MCP server (`env.KEY=value`, `header.Name=Value`, `cwd=`, `disabled=true`)
- `/mcp test <name>` — connect now and report latency and tools
- `/mcp enable <name>` / `/mcp disable <name>` / `/mcp remove <name>` — manage a server
- `/profiles` — list saved profiles, including current/default markers and auth hints
- `/profiles reload` — reload profiles from disk
- `/reload_profiles` — reload profiles from disk
- `/profile` — show the active profile
- `/profile <name>` — switch to a saved profile
- `/profile add <name> provider=<provider> model=<model> [api_mode=chat_completions|responses] [thinking=off|auto|low|medium|high] [base_url=<url>] [api_key_env=<ENV>] [api_key=<KEY>] [default=true|false] [switch=true|false] [header.<Name>=<Value>] [generation.<key>=<value> ...]` — create or update a profile from the TUI (e.g. `thinking=high`, `generation.temperature=0.2`, `generation.extra.min_p=0.05`)
- `/generation` — show effective generation parameters, their sources, and any warnings
- `/generation set <key> <value>` — set a session-only generation override (e.g. `/generation set temperature 0.2`, `/generation set extra.min_p 0.05`)
- `/generation unset <key>` / `/generation clear` — remove one or all session overrides
- `/model` — show the active model
- `/model list` — ask the current endpoint for available models, if supported
- `/model <name>` — override the current profile's model for this session
- `/status` — show current configuration, including the agent tool-loop max-iteration setting
- `/max_iterations <n|-1>` — set the maximum tool-loop iterations for the current session; `-1` means infinite
- `/cwd` — show current working directory
- `/history` — show recent prompt history
- `/history search <text>` — search saved prompt history for matching prompts
- `/context` — show loaded instruction sources, context-window usage, and compaction status
- `/compact` — compact older conversation history now (prune old tool outputs, then summarize the older middle; works even when `PYAGENT_COMPACTION` is off)
- `/skills list` — show available user and project skills (with project auto-trust flag), load state, and diagnostics
- `/skills load <id>` — eagerly load a user or project skill into the system prompt for this session (the model can also activate skills on demand via the `activate_skill` tool)
- `/skills unload <id>` — unload a previously loaded skill from the system prompt
- `/prompt` — show the active system prompt
- `/reload_context` — reload user-global/project `AGENTS.md` files and explicitly loaded skills, reporting added/removed files
- `/extension list` (or `/extensions list`) — show extensions in `~/.pyagent/extensions/`, including disabled ones
- `/extension reload` — re-scan and reload all extensions
- `/extension new <name>` — scaffold a starter extension
- `/extension load <name>` — move (if disabled) into enabled/ and load into the bus this session
- `/extension unload <name>` — remove from the bus this session and move into `disabled/` so it stays unloaded across restarts
- `/extension enable <name>` — move an extension out of `disabled/` so it auto-loads next session (does not load into the running bus)
- `/extension disable <name>` — move an extension into `disabled/` so it does not auto-load next session (unloads it from the running bus if loaded)
- `/extension remove <name>` — permanently delete an extension from disk (checked in both enabled and disabled/)
- `/logging` — show run-logging preference, last log path, and any logging failure (`/log` is an alias)
- `/logging on|off` — enable or disable logging for subsequent prompts; one file per run under `~/.pyagent/logs/`
- `/debug` — show whether the debug pane is currently on or off
- `/debug on|off` — show or hide the debug pane
- `/thinking` — show whether thinking blocks are currently shown or hidden
- `/thinking on|off` — show or hide model thinking blocks (also `Ctrl+T`)

Changing tool mode at runtime resets the current conversation so the updated system prompt is applied cleanly.

Unknown slash commands may suggest a close match. For example, `/stats` may suggest `/status`.

### Profile creation from the TUI

Create or update profiles with `/profile add`. Quote values containing spaces.

```text
/profile add local-14b provider=ollama model=qwen2.5-coder:14b switch=true
/profile add openai-mini provider=openai model=gpt-4.1-mini api_mode=responses api_key_env=OPENAI_API_KEY default=true
/profile add vllm-qwen provider=vllm model="Qwen/Qwen2.5-Coder-32B-Instruct" api_mode=chat_completions base_url=http://localhost:8000/v1 api_key_env=VLLM_API_KEY header.X-Project=PyAgent generation.temperature=0.2 generation.extra.min_p=0.05
```

`generation.<key>=<value>` tokens set generation defaults stored on the profile; `generation.extra.<key>=<value>` passes provider-specific parameters through to the request. See "Generation parameters" for the full semantics.

### Keyboard shortcuts

- `Enter` — send the current prompt
- `Shift+Enter` — insert a newline in the prompt box
- `Ctrl+P` / `Ctrl+N` — move through prompt history
- `↑` / `↓` — scroll the chat transcript
- `PgUp` / `PgDn` — page through the chat transcript
- `Home` / `End` — jump to the top or bottom of the chat transcript
- `Ctrl+L` — clear the conversation
- `Ctrl+T` — show or hide model thinking blocks
- `Ctrl+D` — toggle the debug pane
- `Ctrl+C` — quit the app

## Per-run logging

Logging is **off by default**. Set `PYAGENT_LOGGING` to `on`, `1`, `true`, or `yes` to enable it. Values are case-insensitive and whitespace is ignored. `off`, `0`, `false`, `no`, an empty/unset variable, or an unrecognized value leave logging disabled.

```bash
PYAGENT_LOGGING=on pyagent
PYAGENT_LOGGING=1 pyagent --prompt "Explain this project"
PYAGENT_LOGGING=on pyagent serve
PYAGENT_LOGGING=on pyagent agents run reviewer "Review this change"
```

The setting applies to the TUI (including named-agent chat and `pyagent web`), single-shot CLI, and **all four API execution routes**: `/run`, `/run/stream`, `/agents/{name}/run`, and `/agents/{name}/run/stream`. Runs from the bundled `/ui/` browser interface use the server's setting. Restart the server after changing its environment; there is no per-request logging override.

In the TUI, `/logging on` and `/logging off` override the initial setting for subsequent prompts without changing the environment. `/logging` reports the preference, last run's log path, and any logging error. Successful runs do not add log-path messages to the transcript; use `/logging` when you need the path. Logging failures still produce a visible warning. The startup note and status bar make the preference visible; failed logging is shown as `Log: error`. Changes are allowed between runs. Turning logging off does not delete existing files, and `/clear` resets conversation ancestry without changing the logging preference.

This is independent of `/debug`, browser **Capture debug events**, `include_debug=true`, and Uvicorn access logs. Those settings do not enable or disable saved run files.

### Files and run identity

A **run** is one submitted prompt and its complete model/tool loop, even if it makes several model requests. Each logged run gets its own file:

```text
~/.pyagent/logs/run-<UTC timestamp>-<full UUID>.jsonl
```

`PYAGENT_USER_DIR` relocates the directory to `$PYAGENT_USER_DIR/logs/`. Files use exclusive creation with owner-only permissions where supported. Concurrent runs cannot append to or overwrite another run's file; a filename collision is retried with a fresh UUID. Older `session-*.jsonl` files are left untouched. Unlike the old TUI session logger, a multi-prompt conversation now creates one file per prompt, not one file per logging session. No file is opened merely by launching the TUI or enabling `/logging`; it is opened when a run is prepared.

Regular API responses include `run_id`, and SSE envelopes use the **same ID** as the file and its records. The Python client exposes `RunResponse.run_id` and `AgentRunResponse.run_id` (`None` when talking to an older server). Server-local log paths are not returned by the API. Runs have IDs even with logging disabled, so an ID is not proof that a log exists. Regular responses and terminal SSE `done` events include `log_saved`, which is true only after the producer has written and closed a completed run log without a logging failure. The checkpoint is still revalidated when resumed and may have been removed since; this field is not a retention guarantee. Requests rejected before execution do not create empty run logs.

### JSONL format and checkpoints

The log format has its own `schema_version` (currently `1`). Each line includes `run_id`, a UTC `timestamp`, monotonically increasing `sequence`, `type`, `severityText`, `body`, and record-specific `attributes`. `timeUnixNano` is also included as a decimal epoch-nanosecond string. Log sequence numbers are independent of SSE sequence numbers.

Principal record types:

- `run_start`: original prompt, initial history, optional `parent_run_id`, and allowlisted runtime metadata (source, profile/provider/model/API mode, sanitized endpoint, workspace, context files, skills, skills_activated, extensions, tools, limits, and named-agent revision when applicable).
- `message`: canonical user/assistant/tool messages captured as they are produced, independently of later context compaction. Tool-call IDs and full tool outputs are retained.
- `model_request`: actual message input after context hooks and compaction, including the effective system prompt.
- `compaction`: a context-compaction pass — tool outputs pruned (count/bytes), estimated tokens before/after, whether a summary was produced and how many messages it replaced, any backstop drops, or a summarizer failure.
- `tool_call` / `tool_result`: agent execution events; extension bus events also record hooks and their results.
- `error` / `partial_output`: failures and available partial streamed text. Raw provider debug chunks and individual tokens are not routinely written as separate records.
- `run_end`: final canonical history, final response, outcome (`completed`, `failed`, or `cancelled`), error if any, and whether execution started. Its record timestamp is the completion time. When the provider exposed reasoning, `run_end.thinking` records it separately from `messages`, so resume never replays it as model-visible history.

Repeated runs on the same in-memory agent record the known previous run as `parent_run_id`; `/clear`, reset, and explicit history replacement clear that relationship. Separate API requests do not infer ancestry from matching prompts or timestamps. A parent ID may refer to an unlogged run. CLI/API runs use sources `cli`/`api`; TUI runs use `tui`, and direct Python `Agent` usage defaults to `python`.

Completed checkpoints support **CLI, TUI, and opt-in API/browser conversation resumption** (see below). Final history is the compacted history at the end of the run, while individual message records retain every message as it was produced. A continuation creates a new run linked to the selected checkpoint; it never appends to the old file or replays historical tools. Logs do not restore provider internals, extension memory, or external filesystem state. No history database is introduced: HTTP checkpoint access uses the same read-only file-based session store, and ordinary browser conversations remain local.

### Reliability and privacy

Logging is best-effort. Open/write failures produce a concise diagnostic on stderr (and in the TUI), without changing response stdout or adding terminal SSE events. Generators and files are explicitly closed on completion, error, or cancellation. The streaming producer owns cleanup: a disconnect cannot instantly stop a synchronous model/tool operation, but cleanup follows when it yields control. A crash, forced kill, or disk failure may leave a partial file without `run_end`; treat it as incomplete, never completed. There is no automatic retention, rotation, or deletion.

Extension logging is active **during a logged run**. Startup, shutdown, and idle/between-run extension events outside that lifetime are not captured; current skills and context are included in the next run's metadata/input instead.

**Logs contain sensitive material:** prompts, system instructions, source code, tool results, extension payloads, and prior conversation history may contain secrets. Runtime metadata does not serialize API keys, auth headers, or whole config/environment objects, and endpoint metadata strips URL credentials, query strings, and fragments. This is not general-purpose content redaction. Protect log files and do not publish them without review. Enabling logging partway through a conversation can capture earlier messages in the next run's initial history.

For direct Python use, exhaust or explicitly close the iterator returned by `Agent.run()`, and call `agent.close()` when done. Closing the iterator before its first iteration releases the run without executing the prompt, tools, or extension hooks, and leaves the agent available for another prompt. If logging is enabled, it records a cancelled `run_end` with `started=false`; conversation history and the previous parent run are unchanged. Repeated iterator closes are harmless and do not close the model client. Do not share an agent concurrently between runs; separate server requests use separate agents.

## Resuming saved conversations

A saved **run** is a checkpoint after one prompt's model/tool loop. A conversation consists of runs linked by explicit `parent_run_id` values. The read-only session store discovers these files under `$PYAGENT_USER_DIR/logs/` (default `~/.pyagent/logs/`); it does not create a database or modify logs.

```bash
# Inspect saved runs, grouped by known parent links
pyagent sessions list
pyagent sessions list --limit 50
pyagent sessions show <run-id>

# Open the checkpoint in the terminal TUI, without making a model request
pyagent resume <run-id>

# Submit one new prompt against the restored history and exit
PYAGENT_LOGGING=on pyagent resume <run-id> --prompt "Continue the implementation"

# Explicit runtime overrides for ad hoc (non-named-agent) checkpoints
pyagent resume <run-id> --profile local --model my-model --cwd /new/workspace
```

Use the full UUID shown in the listing. Log basenames are also accepted; arbitrary filesystem paths and log symlinks are rejected. `sessions show` emits JSON with checkpoint metadata, canonical history, validation warnings, and available ancestors. This output can contain sensitive prompts and source code. Listing defaults to the newest 20 runs, grouped by known ancestry, and includes outcomes, resumability, workspace, model/profile or named-agent revision, and parent IDs. Missing ancestors are labelled; matching prompts or timestamps never establish ancestry. Duplicate IDs are ambiguous and cannot be resumed.

Inside the TUI:

- `/sessions` — list saved checkpoints without leaving the current conversation.
- `/sessions show <run-id>` — inspect checkpoint status, message count, and parent chain.
- `/resume <run-id>` — restore a checkpoint while idle.
- `/resume <run-id> --confirm` — explicitly replace a nonempty conversation after the confirmation prompt.

The candidate is validated and initialized before replacing the current agent; a failure keeps the original conversation usable. Discovery/restoration runs in a background worker. The TUI displays checkpoint history without replaying tool events, and restores user prompts into prompt history. Display is bounded to the last 64 checkpoint messages, with long messages/tool results previewed; this display limit is independent of model context. Normal slash commands remain available, including `/logging` and `/clear`. A resumed named agent keeps its definition-controlled settings locked. Switching sessions does not silently change the TUI logging preference.

### What is restored

- **History:** only `run_end.messages`, not a concatenation of repeated model requests, initial histories, and extension events. History is restored exactly as saved (compaction, when enabled, re-applies at the next run rather than on restore). If the checkpoint contains auto-compacted sections, a warning notes that their original detail exists only in the source run logs. The original checkpoint is unchanged.
- **Ancestry:** the next prompt gets a fresh run ID and names the selected checkpoint as its parent. Repeated resumption creates independent branches. Missing ancestors do not prevent resuming a valid, self-contained checkpoint. Reset, `/clear`, and explicit history/context replacement clear ancestry as before.
- **Runtime:** the recorded profile/model and resolved workspace are preferred. Credentials and endpoints come from current profile configuration, never from the log. Ad hoc runs can explicitly override profile, model, and workspace on the CLI; missing profiles/workspaces require resolution rather than silent fallback.
- **Instructions and skills:** current system-prompt, layered `AGENTS.md`, and saved skill resources are loaded with the normal context budgets. Saved system messages are not promoted into active instructions. Missing required skills fail restoration. CLI `--skills` cannot replace saved skills during resume.
- **Named agents:** the saved definition revision is required, not the latest revision. Its restrictions remain authoritative. Relative workspaces use the recorded resolved directory without applying the relative path a second time; absolute definition workspaces must match. Named-agent resumes reject profile/model/workspace overrides. Restore missing definitions or revisions before resuming.
- **Safety:** available tools are restricted to saved tool names intersected with current policy and named-agent restrictions. Saved settings may disable tools/bash or require read-only bash, but cannot enable permissions disabled now. Resumed file tools are workspace-bound, including ad hoc resumes. Bash and custom tools are not a security sandbox. Current iteration/history limits apply; the named definition still controls its own iteration limit.

Runtime differences are reported in the TUI or, for single-shot CLI continuation, on stderr so stdout remains the final response. Current installed extensions have their normal startup lifecycle; historical hooks, tools, and provider-internal reasoning caches are not replayed or restored. Filesystem changes made by earlier tools are neither undone nor recreated.

### Supported checkpoints and limits

Resumption supports only **completed, started runs with a valid terminal checkpoint** in the current versioned `run-*.jsonl` format. Tool-call/result blocks must be complete and consistent. Native Ollama missing call IDs are normalized only where recorded ordered results can be paired by name; this changes restored history, not the source log. No tool results are invented.

Failed/cancelled runs, unstarted runs, and files without `run_end` are inspection-only. A missing terminal record may also mean a run is still active. Truncated/corrupt files and unsupported schemas produce diagnostics; no automatic rewind, repair, or tool retry occurs. Older `session-*.jsonl` files are labelled legacy and require a future migration feature.

The reader enforces 64 MiB per file, 16 MiB per JSONL record, 4,096 checkpoint messages, and 8 Mi characters per message. Each record is limited to 64 JSON nesting levels and 100,000 JSON value nodes. Discovery is capped at 10,000 log files; archive older files if necessary. Files changing during a read are rejected for retry. These limits supplement, rather than replace, the runtime's context budgets.

**Logging remains opt-in.** Opening, inspecting, or restoring a checkpoint creates no run file and sends no prompt. Only an explicitly submitted new prompt starts a run. If logging is disabled, resumption still works but later prompts are not saved; the startup notice warns about this. Enable `PYAGENT_LOGGING=on` or `/logging on` to retain future checkpoints.

Interrupted-run recovery and legacy import remain unsupported. HTTP checkpoint access is separately opt-in, as described below. Ordinary API requests remain caller-history-managed, and browser history remains local to IndexedDB/local storage.

### API and browser resumption

Saved logs can contain source code, prompts, instructions, and sensitive tool output. HTTP browsing and resumption are **disabled by default**, independently of logging. To enable them on a trusted local server:

```bash
PYAGENT_SESSION_API=on PYAGENT_LOGGING=on pyagent serve
```

`PYAGENT_SESSION_API` accepts the same case-insensitive boolean values as `PYAGENT_LOGGING`. Restart the server after changing its environment. The session opt-in is separate from `PYAGENT_SERVER_API_KEY`: when server authentication is disabled, anyone with access to the enabled server can inspect saved history, and the other tool/resource APIs already require trusted callers. When server authentication is enabled, the same bearer token is required for session browsing/resumption as for every other protected API. Do not expose an unauthenticated server to untrusted networks or users.

Read-only endpoints:

- `GET /sessions/capabilities` — `{ "resume_supported": true, "enabled": true|false }`. Available without the opt-in; does not inspect files. New clients probe this before posting a resume request so older servers cannot silently ignore the new field.
- `GET /sessions?limit=20&offset=0` — paginated `runs`, `total`, `unavailable_count`, `offset`, and `limit`. Limits are 1–100. Summaries include UUID, explicit parent/conversation IDs, timestamp, prompt preview, outcome/resumability, runtime hints, and warnings. Legacy/corrupt entries without usable identities are counted, not exposed by filename. Pagination limits the response; discovery still uses the bounded session-store scan.
- `GET /sessions/{run_id}` — one summary plus canonical `messages` and saved `skills`. This is an explicit sensitive-history read, not agent startup. Runtime resources are revalidated when a prompt is submitted. Failed/cancelled/unstarted runs are inspection-only and have no resumable message payload.

The endpoints send `Cache-Control: no-store`. Only UUID lookup is accepted over HTTP, not filenames or arbitrary paths. Responses allowlist runtime metadata and do not expose whole configurations, credential fields, or log paths. Conversation content itself is **not redacted** and may contain secrets.

All four execution routes accept `resume_from_run_id`: `/run`, `/run/stream`, `/agents/{name}/run`, and `/agents/{name}/run/stream`.

```bash
curl http://127.0.0.1:8000/sessions
curl 'http://127.0.0.1:8000/sessions/<run-id>'

curl -N http://127.0.0.1:8000/run/stream \
  -H 'Content-Type: application/json' \
  -d '{"message":"Continue the implementation","resume_from_run_id":"<run-id>"}'
```

- Omit `messages` and `skills` entirely when resuming; even explicit empty arrays conflict. The server loads canonical history from the checkpoint, never merges it with caller history.
- Ad hoc checkpoints use `/run` or `/run/stream`. Optional `profile`, `model`, and `cwd` overrides follow CLI resume rules and are reported in restoration warnings.
- Named checkpoints must use the matching `/agents/{name}/run[/stream]` route. Omit `cwd`; the saved resolved workspace is used without reapplying relative paths. Omit `revision` to use the saved revision, or supply exactly that revision. The latest definition is not substituted.
- Restoration/validation happens before a stream starts. Disabled access returns `403`, missing checkpoints `404`, invalid/unresumable or mismatched checkpoints `409`, conflicting history/skills or unsupported runtime overrides `400`, and invalid UUIDs/request schemas/query bounds `422`. No run log is created for these rejected requests.
- Regular responses and resumed SSE `start`/`done` data identify `parent_run_id` and contain restoration `warnings`. Each execution still has a fresh `run_id`. `log_saved` is reported only once execution/log cleanup has completed; logging failures do not turn a successful model response into a terminal SSE error.
- Ordinary `messages` requests are unchanged and do not infer ancestry. There is no per-request logging override, durable server session object, or automatic replay/recovery.

The Python client exposes `session_capabilities()`, `list_sessions(limit=20, offset=0)`, and `show_session(run_id)`. Its `run()`, `stream_run()`, `run_agent()`, and `stream_agent()` methods accept `resume_from_run_id`. `RunResponse` / `AgentRunResponse` also expose `parent_run_id`, `log_saved`, and `warnings`, with backward-compatible defaults for older servers:

```python
client = PyAgentClient("http://127.0.0.1:8000")
checkpoint = client.show_session(run_id)
answer = client.run("Continue", resume_from_run_id=checkpoint["run_id"])
# Named checkpoints: client.run_agent("reviewer", "Continue", resume_from_run_id=run_id)
# Only use answer.run_id as a saved continuation candidate when answer.log_saved is True.
```

#### Browser workflow

On **Chat**, choose **Saved checkpoints**, then select a completed entry to expand its details inline, then **Import as new conversation**. The selected entry stays highlighted and its resume action opens next to it, so inspecting a checkpoint does not require scrolling past the list. Importing creates a new browser-local conversation without replacing an existing one, calling the model, or replaying tools. Canonical history is rendered locally, with saved system messages excluded from the active browser history. IndexedDB and its existing fallback remain the conversation store.

Imported conversations use **saved-checkpoint mode**: runtime controls are pinned, and each submitted prompt sends only its checkpoint reference and the new prompt over the existing POST-fetch SSE path. The saved named-agent revision and resolved workspace remain authoritative. On successful completion, `log_saved=true` allows the browser to use the new run ID for the next continuation; source logs remain immutable and branches stay independent.

If logging is off/fails, the request fails, or the stream is stopped/interrupted, the transcript stays local but the browser does **not** silently reuse the older checkpoint. Successful unsaved output remains in local canonical history; partial/failed output is display-only, outside the last confirmed model checkpoint. Enable server logging for future saved continuations, deliberately re-import an available checkpoint, or choose **Fork locally with current settings**.

A local fork requires confirmation and creates another conversation using the last confirmed model history, the current default ad hoc profile/model, and the saved resolved directory. Named-agent/saved tool restrictions, saved skills, and server ancestry do not carry into this explicit ordinary-chat mode. A warning about potentially completed side effects is included in both the transcript and model history. Review the filesystem and runtime settings before continuing; a failed/stopped run is not proof that no tools ran. The original imported conversation is preserved. Existing ordinary local conversations continue to send their own `messages` as before.

## Context compaction

PyAgent can keep long-running sessions inside the model's context window with built-in compaction. It is **off by default**; enable it with `PYAGENT_COMPACTION=on`. Removed `PYAGENT_MAX_HISTORY_MESSAGES` and `PYAGENT_MAX_PREVIOUS_TOOL_RESULT_CHARS` no longer exist.

At the start of each tool-loop iteration, PyAgent estimates the size of the conversation (a chars-per-token estimate calibrated against provider-reported usage — OpenAI-compatible `stream_options` usage, Responses API usage, and Ollama token counts are all consumed when available). Under the soft budget nothing happens; over it, a three-stage pipeline runs:

1. **Prune** — tool outputs older than the keep-recent window are replaced with a short stub (original length, tool name, first 200 characters). No model call needed; this recovers most context in tool-heavy sessions. The newest tool results are always kept intact, and tool-call/result pairs are never split.
2. **Summarize** — if still over budget, everything except the pinned prefix (the system prompt and the first user message) and the recent window is summarized by the active model into a structured brief: goal, constraints, decisions, artifacts, findings, open items. The summary replaces the summarized span as a single marked message. Prior summaries are folded into subsequent ones, so repeated compactions stay coherent, and the marker tells the model that recent messages take precedence.
3. **Backstop** — if history still exceeds the hard budget (for example, the summarizer failed), the oldest non-pinned blocks are dropped and an explicit marker records how many. Nothing is ever dropped silently.

Compaction never calls the model mid-stream, keeps the Responses-API path unchanged, and is recorded in run logs as a `compaction` record. The TUI and browser show a one-line notice when it fires; `/context` shows the current estimate, the effective budgets, and the last compaction; `/compact` forces a pass on demand (works even when compaction is disabled by environment). Compacted history round-trips through checkpoints as ordinary messages; resume restores it as-is and warns when the checkpoint contains compacted sections.

Compaction is lossy by design. If you log your runs, pre-compaction detail remains in `message` records even after the live history has been summarized away.

## Configuration reference

### Core environment variables

- `PYAGENT_LOGGING` — enable per-run JSONL logs across TUI, CLI, and API; default `off`; accepts `on|off`, `1|0`, `true|false`, `yes|no` (see "Per-run logging")
- `PYAGENT_SESSION_API` — opt in to sensitive saved-checkpoint HTTP browsing/resumption; default `off`; accepts the same boolean values as `PYAGENT_LOGGING`; independent of whether new runs are logged
- `PYAGENT_SERVER_API_KEY` — optional shared bearer token for `pyagent serve`; unset or empty disables server authentication. Public paths are limited to the browser UI shell/assets, `/health`, and API documentation; `/version` and all data/action APIs require `Authorization: Bearer <value>` when enabled. This setting does not affect the local TUI, single-shot CLI, or `pyagent web`.
- `PYAGENT_PROFILE` — default profile name to select
- `PYAGENT_MODEL_PROFILES_PATH` — path to the JSON profile file, overriding `~/.pyagent/profiles.json`
- `PYAGENT_SYSTEM_PROMPT_PATH` — path to the system prompt text file, overriding `~/.pyagent/system_prompt.txt`
- `PYAGENT_REQUEST_TIMEOUT` — request timeout in seconds
- `PYAGENT_MAX_ITERATIONS` — maximum tool loop iterations per user turn; `-1` means infinite
- `PYAGENT_COMPACTION` — enable built-in context compaction; default `off`; accepts `on|off`, `1|0`, `true|false`, `yes|no`
- `PYAGENT_CONTEXT_WINDOW` — context window of the active model in tokens; `0` (default) means unknown, which selects conservative built-in budgets
- `PYAGENT_COMPACTION_SOFT_TOKENS` — compaction is considered once estimated history passes this many tokens; `0` = auto (65% of the window, or 24k when unknown)
- `PYAGENT_COMPACTION_HARD_TOKENS` — hard ceiling enforced by dropping oldest non-pinned blocks if the summarizer cannot keep up; `0` = auto (85% of the window, or 32k)
- `PYAGENT_COMPACTION_KEEP_RECENT_TOKENS` — verbatim recent window that is never summarized; `0` = auto (25% of the window, or 8k)
- `PYAGENT_COMPACTION_MAX_SUMMARY_TOKENS` — maximum tokens for each summary call (default `1024`)
- `PYAGENT_COMPACTION_MODEL` — model to use for compaction summaries; default is the active profile's model
- `PYAGENT_STREAM_BATCH_INTERVAL` — UI flush interval in seconds
- `PYAGENT_USER_DIR` — root for reusable prompts, versioned agent definitions and revision history, tools, skills, extensions, logs, and user-global `AGENTS.md`; default `~/.pyagent`. It does not relocate model profiles or the active system prompt: use `PYAGENT_MODEL_PROFILES_PATH` and `PYAGENT_SYSTEM_PROMPT_PATH` for those files.
- `PYAGENT_AGENTS_DIR` — cross-client Agent Skills directory; default `~/.agents/skills`. Skills found there are discovered alongside `~/.pyagent/skills`.

### Tool environment variables

- `PYAGENT_TOOLS_ENABLED` — enable or disable all model tool calling for the session; default `true`
- `PYAGENT_BUILTIN_TOOLS_ENABLED` — register built-in tools (`bash`, file tools, search/edit tools); default `true`
- `PYAGENT_BASH_ENABLED` — enable or disable bash execution; default `true` (when `false`, the bash tool remains registered but returns a disabled-by-configuration error)
- `PYAGENT_BASH_READONLY_MODE` — restrict bash to read-only command prefixes
- `PYAGENT_BASH_TIMEOUT_DEFAULT` — default bash timeout in seconds
- `PYAGENT_BASH_TIMEOUT_MAX` — maximum bash timeout in seconds; larger per-call timeouts are clamped to this (default `600`)
- `PYAGENT_BASH_BLOCKED_SUBSTRINGS` — comma-separated dangerous bash fragments to block
- `PYAGENT_BASH_READONLY_PREFIXES` — comma-separated allowed prefixes in read-only mode
- `PYAGENT_USER_TOOLS_ENABLED` — discover and register external tools under `~/.pyagent/tools/`; default `true`
- `PYAGENT_USER_TOOL_TIMEOUT` — wall-clock timeout in seconds for each external tool invocation; default `60`
- `PYAGENT_USER_TOOL_DESCRIBE_TIMEOUT` — wall-clock timeout for the `describe` schema fetch; default `10`
- `PYAGENT_TOOL_RUNNER` — executable used to run external tools; default `uv`

These tool environment variables apply to the TUI, single-shot CLI mode, and agents created by the HTTP API server process.

### MCP environment variables

- `PYAGENT_MCP_ENABLED` — enable MCP server connections and tool registration; default `true`
- `PYAGENT_MCP_CONNECT_TIMEOUT` — seconds to wait for an MCP server to connect and list tools; default `15`
- `PYAGENT_MCP_CALL_TIMEOUT` — seconds to wait for an MCP tool call before returning an error to the model; default `60`

### Fallback profile environment variables

Used when no profile file exists:

- `PYAGENT_PROVIDER`
- `PYAGENT_MODEL`
- `PYAGENT_BASE_URL`
- `PYAGENT_API_MODE` — `chat_completions` (default) or `responses`
- `PYAGENT_THINKING` — `off` (default), `auto`, `low`, `medium`, or `high`
- `PYAGENT_API_KEY`
- `PYAGENT_API_KEY_ENV`

### Profile JSON fields

- `provider` — provider type: `ollama`, `openai_compatible`, `openai`, or `vllm`
- `base_url` — endpoint base URL
- `model` — model name
- `api_mode` — OpenAI API mode: `chat_completions` (default) or `responses`; only `chat_completions` is valid for native Ollama profiles
- `thinking` — `off` (default), `auto`, `low`, `medium`, or `high`; see "Thinking / reasoning"
- `api_key` — inline API key, if needed
- `api_key_env` — environment variable containing the API key
- `headers` — optional object of extra HTTP headers
- `httpx_kwargs` — optional object of keyword arguments passed to `httpx.Client` for OpenAI-compatible profiles only
- `http_kwargs` — legacy alias for `httpx_kwargs`
- `generation` — optional object of generation (sampling) parameters; see "Generation parameters"

## Extensions

Extensions are Python packages that observe and modify the agent loop through a **synchronous event bus**: they subscribe to lifecycle events, run deterministic logic (e.g. safeguards), and **inject skills into the system prompt for one turn only**. Extensions live under `~/.pyagent/extensions/` and are managed with the `/extension` command.

Each extension is a **self-contained package directory** that colocates its script, skills, and tools:

```
~/.pyagent/extensions/<name>/
├── __init__.py        # the extension script (register(bus, name))
├── skills/            # *.md skills injected via ctx.add_skill("<key>")
└── tools/             # *.py UV-script tools, discovered only while loaded
```

A bare `~/.pyagent/extensions/<name>.py` file is also accepted (backward compatible), but only a package directory can carry colocated `skills/` and `tools/`.

Extensions are intentionally minimal and one-directional: PyAgent emits events and honors skill text; extensions subscribe and decide what to do. An extension's skills and tools are **only discoverable while the extension is loaded** — unloading (or not loading) an extension hides its skills and tools again. `/extension new <name>` scaffolds a starter package with empty `skills/` and `tools/` dirs.

### What an extension can do

- **Handle lifecycle events** — observe or intercept `input`, `before_agent_start`, `turn_start`, `context`, `message_start`, `message_end`, `tool_call` (block or rewrite), `tool_result` (filter, redact, or end the run), `turn_end`, `agent_end`, `model_select`, `session_start`, `session_shutdown`.
- **Inject a skill for one turn** via `ctx.add_skill(key)` — the skill's Markdown (under `~/.pyagent/extensions/<name>/skills/<key>.md`) is appended to the system prompt **for the turn in which it is declared** (when declared at `turn_start`/`before_agent_start`/`input`) or **next turn** (when declared at `turn_end`), and auto-expunged after. The skill is resolved against the *declaring* extension's `skills/` dir, so it is only reachable while that extension is loaded. Lean by default, ephemeral by design. (The legacy `~/.pyagent/skills/extensions/<key>.md` location is still read as a fallback for existing setups.)
- **Run deterministic logic** — safeguards, argument rewrites, result redaction. All logic lives in the extension file itself; no network, no state external to the turn.

### The event catalog

Events are emitted synchronously from the agent loop; handlers are called in load order. A handler returns a dict to mutate behavior. For veto fields (`blocked`, `cancel`), the first handler to set a truthy value short-circuits; for other fields the last writer wins. A handler that raises is isolated — the bus logs the fault and continues, so one broken extension never halts the loop. Handlers are **synchronous only**; an accidental `async def` return is closed and ignored.

| Event | Payload | Notable return fields |
|-------|---------|----------------------|
| `input` | `{text, source}` | `action: "continue"\|"transform"\|"handled"`, `text` |
| `before_agent_start` | `{prompt, system_prompt}` | `system_prompt` (replace; append to `event["system_prompt"]` to keep the base prompt) |
| `agent_start` | `{}` | — |
| `turn_start` | `{turn_index, timestamp}` | — |
| `context` | `{messages}` (deepcopy) | `messages` (prune/redact the request only; stored history untouched) |
| `message_start` | `{message: {role: "assistant"}}` | — |
| `message_end` | `{message}` | `message` (replace the finalized assistant message) |
| `tool_call` | `{tool_call_id, name, input}` | `blocked: bool`, `reason`, `input` (mutate arguments) |
| `tool_result` | `{tool_call_id, name, input, content, details, is_error}` | `content`, `is_error` (filter/redact), `end_run: bool` (finish the run after this result) |
| `turn_end` | `{turn_index, message, message_count, tool_results}` | — |
| `agent_end` | `{messages}` | — |
| `model_select` | `{model, previous_model, source}` | — |
| `session_start` | `{reason}` | — |
| `session_shutdown` | `{reason}` | — |

The `context` event's `messages` is a deep copy (only allocated when a handler exists); mutating it affects only the LLM request, never the stored conversation.

A `tool_result` handler that returns a truthy `end_run` finishes the run after that result, without another model request. Use it when a tool has handed control to a person, such as an approval prompt or a form, and the model must not continue until they answer. The result is saved as usual. Tool calls later in the same assistant message are not executed and do not reach the `tool_call` or `tool_result` handlers; each is answered with `Not run: the run ended after an earlier tool call.` so the conversation stays valid for the next request. Run events still report each of them as a `tool_call` followed by a `tool_result` with `is_error: true`. `turn_end` and `agent_end` still fire, and the run ends with the ordinary `assistant_done` event (`done` over SSE) whose content is whatever the model wrote before the tool call, often an empty string. The run is logged as completed and can be resumed. `end_run` is not a veto field: the last handler to set it wins.

### Writing an extension

An extension is a package (`~/.pyagent/extensions/<name>/__init__.py`) exposing a module-level `register(bus, name)`. Subscribe with `@bus.on(...)` — the scoped `bus` auto-tags your handlers so `/extension unload <name>` can remove them. Return a dict to mutate the payload, or `None` to pass through. Drop skill Markdown into `<name>/skills/` and UV-script tools into `<name>/tools/`; both are discovered only while the extension is loaded.

```python
# ~/.pyagent/extensions/safeguard/__init__.py
def register(bus, name):
    @bus.on("tool_call")
    def on_tool_call(payload, ctx):
        # Veto key: first truthy value short-circuits.
        if payload["name"] == "bash" and "rm -rf" in payload["input"].get("command", ""):
            return {"blocked": True, "reason": f"{name} blocks destructive commands"}
        return None

    @bus.on("turn_end")
    def on_turn_end(payload, ctx):
        # Inject a skill next turn once the conversation grows. The skill text
        # is read from ~/.pyagent/extensions/safeguard/skills/guide.md; it is
        # injected for one turn only and auto-expunged. Re-declare each turn
        # to persist.
        if payload.get("message_count", 0) > 20:
            ctx.add_skill("guide")
```

**Context (`ctx`) surface:** `ctx.extension` (this extension's name), `ctx.add_skill(key)` (declare a skill — this turn if called from `input`/`before_agent_start`/`turn_start`, otherwise next turn), `ctx.log` (the active run's `SessionLogger`, or a no-op outside a logged run). That is the entire surface — there is no `ctx.agent`, `ctx.config`, `ctx.ui`, or `ctx.bus`.

### How skills are injected (and removed)

Extension skills live under `~/.pyagent/extensions/<name>/skills/<key>.md` and are **hidden** from normal skill discovery (`list_skills` never lists them). The flow:

1. During an event, a handler calls `ctx.add_skill(key)`.
2. The intent is routed based on *when* it is declared:
   - Declared at `input`, `before_agent_start`, or `turn_start` → injected into the system prompt **this turn** (the prompt is recompiled after `turn_start` fires, so the skill reaches the LLM in the same turn — this is the natural place to declare an always-on skill like a coder assistant).
   - Declared at `turn_end` (or any later event) → applied **next turn** (one-turn lag, rotated in at the top of the next turn).
3. The agent appends each declared skill's Markdown to the system prompt (total budget `MAX_EXTENSION_SKILLS_CHARS = 15_000`, truncated if exceeded; missing/unreadable files are skipped).
4. At the end of the turn the injection is **wiped** — to keep the skill every turn, the extension re-declares it each turn (e.g. at every `turn_start`).

The system prompt is split into a stable **base** (file content + tool notes + project context, plus any `before_agent_start` rewrite) and an **extension-skill suffix** recomputed from the active skill set. The suffix is re-injected after every `turn_start` without clobbering the base.

A `before_agent_start` handler that returns `system_prompt` **replaces** the base prompt (extension skills are still appended after); to *augment*, read `payload["system_prompt"]` and append.

### Managing extensions

```
/extension list                       # show extensions in ~/.pyagent/extensions/
/extension reload                     # re-scan and reload all extensions
/extension new <name>                 # scaffold a starter extension
/extension load <name>                # move (if disabled) into enabled/ and load into the bus this session
/extension unload <name>              # remove from the bus this session AND move into disabled/ (stays unloaded across restarts)
/extension enable <name>             # move an extension out of disabled/ so it auto-loads next session (does not load into the running bus)
/extension disable <name>            # move an extension into disabled/ so it does NOT auto-load next session (unloads it from the running bus if loaded)
/extension remove <name>              # permanently delete an extension from disk (checked in both enabled and disabled/)
```

`/extension` is also accepted as `/extensions`.

- `load`/`unload` operate on the in-memory bus (no manifests) and also rebuild the external-tool registry so a loaded extension's colocated `tools/` becomes discoverable (and an unloaded extension's tools disappear).
- `unload` persists: it moves the extension into `disabled/` and removes it from the bus, so it will **not** be re-loaded on the next session until you run `/extension load <name>` again. Use `unload` when you want "off now, off next time" in one step.
- `disable` is `unload` minus nothing — it moves the extension to `disabled/` and, if it was loaded in the current session, detaches it from the bus. It will not auto-load next session. Use `disable` when you only care about startup behavior, not the current bus.
- `enable` is the inverse of `disable`: it moves the extension back out of `disabled/` so it will auto-load on the next session. It does **not** load the extension into the current running bus — run `/extension load <name>` (or `/extension reload`) afterward to load it now.
- `reload` clears all handlers and re-scans the directory (idempotent: no double-subscribe). A failing extension is logged and skipped at load — it never blocks startup.

The `~/.pyagent/` layout:

```
~/.pyagent/
├── extensions/                 # one package directory per extension
│   └── safeguard/
│       ├── __init__.py         # register(bus, name)
│       ├── skills/             # *.md (hidden from list_skills; loaded-gated)
│       │   └── guide.md
│       └── tools/              # *.py UV-script tools (loaded-gated)
│           └── helper.py
├── skills/                     # user-global skills (always discoverable)
└── tools/                      # global UV-script tools (always discoverable)
```

### Reference examples

Two examples ship under [`examples/extensions/`](examples/extensions/):

- **[`examples/extensions/template/`](examples/extensions/template/)** — a copy-paste starter showing an event handler (safeguard) and a one-turn skill injection.
- **[`examples/extensions/compaction/`](examples/extensions/compaction/)** — a deterministic reference for *custom* compaction policy via an extension: a `turn_end` handler injects the `compaction` skill once the conversation grows past a soft threshold, and the `compact_context` tool (reference script at [`examples/tools/compact_context.py`](examples/tools/compact_context.py)) performs a head/tail condenser. PyAgent also ships built-in compaction (see [Context compaction](#context-compaction)), which is what most users want; this example shows how to layer your own context-management policy on top. Copy it to `~/.pyagent/extensions/compaction/`, drop the tool into its `tools/` dir, then `/extension reload`.

Each example has a `__main__` self-check (`PYTHONPATH=. python examples/extensions/template/__init__.py`).

### Logging and fault isolation

Extensions log through `ctx.log` (the active run's `SessionLogger`, or a no-op outside a logged run); do **not** call `logging.getLogger(...)`. Bus events and handler faults during logged runs are recorded automatically. Startup/shutdown and idle events outside a run are not captured. A handler that raises is caught per-emit, logged with the event/handler/extension/traceback, and skipped — the payload is unaffected and the loop continues.

## Development

Quick smoke test:

```bash
python -m unittest -v
```

For non-trivial Python changes, run the complete compile and test checks:

```bash
python -m py_compile pyagent/*.py test*.py
python -m unittest -v
```

For browser UI changes, also run:

```bash
cd web
npm ci
npm run typecheck
npm test
npm run build
```

`npm run build` refreshes the tracked production assets under `pyagent/webui/dist/`. Commit those assets with the frontend source change.

### Continuous integration

GitHub Actions runs on pull requests, pushes to `main`, and manual dispatch:

- Python compile checks and the full `unittest` suite on Python 3.10, 3.11, and 3.12.
- Browser typecheck, tests, production build, and a check that the committed `pyagent/webui/dist/` assets are current.
- sdist/wheel builds, wheel metadata/content checks, and an installed-wheel CLI/client smoke test in a Python-only environment.

CI is validation only. It does not publish packages, create release tags, or change the version in `pyproject.toml`.

See [CONTRIBUTING.md](CONTRIBUTING.md) for change/review guidance and [RELEASING.md](RELEASING.md) for the manual release checklist.
