# PyAgent architecture

This document describes the architecture that the stabilization policy protects. It applies to the current 0.18.x design and is intended to make future changes easier to review, not to prevent the project from evolving.

For compatibility and release rules, see [STABILITY.md](STABILITY.md). For deployment and vulnerability-reporting guidance, see [SECURITY.md](SECURITY.md).

## System shape

PyAgent is a **local-first, single-user modular monolith**. The terminal UI, command-line interface, HTTP API, Python client, and browser UI are delivery surfaces over the same agent, tool, configuration, and persistence code.

```text
Textual TUI       CLI       HTTP API       Python client       Browser UI
    \              |            |               |                 /
     \-------------+------------+---------------+----------------/
                                  |
                    commands and agent services
                                  |
                         Agent execution loop
                    /             |              \
          model adapters     context assembly    ToolRegistry
          Ollama/OpenAI      skills/compaction   built-in/external/MCP
                    \             |              /
                     extensions and event bus
                                  |
                    run logs / checkpoints / resume
```

The process and module boundaries are intentional:

- The core agent loop is synchronous and owns canonical conversation history.
- HTTP streaming adapts that synchronous iterator to an asynchronous SSE response.
- Provider-specific request and response formats stay in the model-client layer.
- All model-callable capabilities pass through the same tool registry.
- Persistent state is file-based and owned by the user.
- The browser is a client of the HTTP API; it is not a second agent runtime.

## Module responsibilities

| Area | Primary modules | Responsibility |
| --- | --- | --- |
| CLI | `main.py`, `cli_output.py`, `cli_run.py`, `commands.py` | Argument parsing, command dispatch, scripting envelope, exit codes, shared CLI execution/reporting |
| Terminal UI | `ui.py` | Textual rendering, prompt/history interaction, slash commands, profile and session controls |
| HTTP API | `api.py`, `streaming.py` | FastAPI routes, request validation, optional bearer authentication, SSE framing, streaming lifecycle |
| Python client | `client.py`, `__init__.py` | Dependency-free synchronous HTTP/SSE client and public response types |
| Browser UI | `web/`, `pyagent/webui/` | Preact source, browser-local conversations, and packaged static assets served under `/ui/` |
| Agent runtime | `agent.py`, `agent_definitions.py`, `resume.py` | Canonical history, model/tool loop, reusable definitions, fresh-agent checkpoint restoration |
| Model access | `llm_client.py`, `model_profiles.py`, `generation.py` | Provider adapters, named profiles, API-mode selection, thinking controls, normalized sampling parameters |
| Tools | `tools.py`, `external_tools.py`, `mcp_config.py`, `mcp_runtime.py` | Built-in tools, UV-script tools, MCP configuration and sessions, one registry and dispatch path |
| Context | `project_context.py`, `skills.py`, `compaction.py` | Layered instructions, Agent Skills discovery/activation, bounded context, lossy-but-explicit compaction |
| Extensions | `extensions/` | Synchronous event bus, handler isolation, scoped ephemeral skills and tools |
| Persistence | `run_logging.py`, `session_logger.py`, `session_store.py` | Per-run JSONL records, safe metadata, read-only checkpoint discovery and validation |
| Shared views | `profile_views.py`, `tool_report.py`, `mcp_report.py`, `session_views.py` | Consistent, secret-aware CLI/API representations |
| User paths/resources | `user_runtime.py`, `resources.py`, `extension_resources.py` | User-directory layout and managed prompts, skills, tools, and extensions |

## Execution lifecycle

1. A frontend resolves configuration, a model profile or named agent definition, a workspace, and any request-level overrides.
2. The agent composes its base instructions, layered `AGENTS.md` context, skill catalog or eager skills, tool notes, and extension contributions.
3. A provider adapter sends the request and normalizes streamed answer text, reasoning, tool calls, and usage into the core event model.
4. Tool calls are dispatched through `ToolRegistry`. Results are appended to canonical history and returned to the model.
5. The loop ends with a finalized assistant response or an explicit error/cancellation. Logging and streaming cleanup belong to the execution path that owns the run.
6. API streams expose versioned SSE events with one terminal `done` or `error`; the producer owns agent and log cleanup.

A run is one submitted prompt and its complete model/tool loop. A conversation is a set of runs linked by explicit parent IDs, not a provider-side session.

## Stable core invariants

These invariants are the compatibility-first part of the architecture. Changing one requires the overhaul review described in [STABILITY.md](STABILITY.md).

### CORE-1: Local-first modular monolith

The default deployment is one local process acting for one user. TUI, CLI, API, and web surfaces share the same core rather than maintaining separate implementations. Multi-tenant isolation and distributed execution are not implied.

### CORE-2: Canonical, local conversation history

`Agent` owns the canonical message history. Provider adapters translate that history but do not become its source of truth. The Responses integration remains locally history-managed and uses `store=false`.

### CORE-3: Normalized streaming and separate reasoning

Provider-specific streaming is normalized before it reaches frontends. Reasoning is surfaced as display data (`thinking_delta` and related fields), never merged into assistant answer content or replayed as model-visible history.

### CORE-4: One tool registry and explicit trust boundaries

Built-in, external, and MCP tools share registration, allowlist, event, truncation, and logging behavior. Precedence is built-in, then external, then MCP. External tools use the documented `describe`/`invoke` UV-script contract; MCP tool names are namespaced. None of these mechanisms is represented as a security sandbox.

### CORE-5: Explicit context construction and compaction

Instruction sources, skill activation, and context budgets are visible and bounded. Compaction is optional, operates only at loop boundaries, pins the system and first user messages, preserves tool-call/result blocks, and leaves explicit markers when it prunes, summarizes, or drops content.

### CORE-6: Immutable runs and non-replaying resume

Each logged run has its own versioned JSONL file and UUID. Source logs are never appended to or rewritten by continuation. Resume restores only a validated completed `run_end` checkpoint into a fresh agent, applies current policy and credentials, and never replays historical tools, hooks, or provider-internal state.

### CORE-7: Shared public contracts

The CLI envelope and exit codes, HTTP/OpenAPI behavior, SSE schema, Python client, documented configuration, and extension event catalog are public contracts. Human-readable presentation may improve without silently changing those contracts.

### CORE-8: Conservative security defaults

Logging and HTTP checkpoint access are opt-in. Server authentication is optional and is not a multi-user authorization system. Project-local MCP configuration is not auto-discovered. Per-run MCP credentials remain in memory and are never intentionally persisted. Redaction is targeted, not a guarantee that arbitrary content is secret-free.

### CORE-9: Trusted, synchronous extensions

Extensions run in process with user privileges. The event bus is synchronous, handler failures are isolated, and the extension context is deliberately narrow. Extension-provided skills and tools are available only while their extension is loaded.

### CORE-10: Lightweight packaging

The Python wheel contains the browser UI's static build. Node and Vite are development tools only. Ordinary browser conversation history remains browser-local unless a future persistence design explicitly changes it.

## Versioned formats

Package versioning and data-format versioning are independent.

| Format | Current version | Compatibility expectation |
| --- | --- | --- |
| Agent definitions | `schema_version = 1` | Validate explicitly; reject unsupported versions |
| MCP configuration | `version = 1` | Preserve the `mcpServers` shape and validation rules |
| Run logs/checkpoints | `schema_version = 1` | Readers must remain bounded and reject unsupported or corrupt records safely |
| SSE event envelope | `schema_version = 1` | Preserve event identity, sequencing, and terminal semantics |
| External-tool schema cache | `CACHE_VERSION = 1` | Cache invalidation may change; the external tool contract is separate |
| External tool manifest | Manifest `version`, currently `"1"` | Preserve `describe`/`invoke` behavior and JSON argument passing |
| Profile JSON | No explicit schema version | Treat fields and resolution semantics as a public compatibility surface |

## What is not architecturally frozen

The following may change behind the public contracts:

- Private helper functions and internal module organization.
- Exact Textual layout, browser styling, and human-readable wording.
- Performance optimizations, caching internals, and test organization.
- Provider SDK implementation details, provided normalized behavior remains compatible.
- Additional providers, tools, optional fields, commands, or endpoints that follow the compatibility policy.

Large modules are not automatically targets for rewrites. Refactoring should be tied to a defect, testability problem, or clear maintenance benefit.

## Changes that require an overhaul review

Examples include:

- Multi-tenant or untrusted-user execution.
- A real sandbox or privilege-isolation boundary.
- Distributed/background execution or an asynchronous core rewrite.
- Replacing user-owned files with a database as the canonical store.
- Provider-managed canonical history.
- Incompatible run-log, checkpoint, CLI, API, SSE, or extension contracts without migration.
- Automatic loading of project-local executable configuration.
- Server-side browser conversation persistence that changes the current ownership model.

An overhaul proposal must include a threat model, migration and rollback plan, compatibility fixtures, and an explicit versioning decision. A security emergency may require expedited action, but it does not remove the need to document the tradeoff.