# Changelog

All notable user-facing changes to PyAgent are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Package versioning follows the pre-1.0 and future 1.0 policy in [STABILITY.md](STABILITY.md); data-format versions are tracked independently.

**Backfill note:** this changelog was created after the 0.18.4 release, when the repository had no release tags. Entries from 0.16.0 onward were curated from version-bump commits and their associated changes. Earlier history is summarized by milestone and is not exhaustive.

## [Unreleased]

## [0.18.7] - 2026-12-23

### Changed

- `PYAGENT_BASH_BLOCKED_SUBSTRINGS` now preserves each configured fragment verbatim instead of trimming leading/trailing whitespace as it did in 0.18.6. Custom policies can therefore retain the same significant boundary spaces as the built-in defaults (`"sudo "`, `" dd "`), avoiding the overbroad bare-`sudo` and bare-`dd` matches fixed for the defaults in 0.18.6. Empty comma-separated entries are still ignored; incidental whitespace after commas is now part of the fragment and should be avoided unless intended. `PYAGENT_BASH_READONLY_PREFIXES` uses the same parser, but read-only prefix matching continues to ignore surrounding whitespace.

## [0.18.6] - 2026-12-23

### Fixed

- Fixed `AppConfig.from_env()` stripping significant leading/trailing whitespace from the built-in `bash_blocked_substrings` defaults when `PYAGENT_BASH_BLOCKED_SUBSTRINGS` is unset. The defaults were round-tripped through the comma-separated parser, which trims each fragment, turning `"sudo "` into `"sudo"` and `" dd "` into `"dd"`. The bare `dd` fragment then blocked any command containing those two letters — including read-only commands such as `grep -n "add_parser" ...` — and the bare `sudo` fragment blocked words such as `sudoers`. The built-in defaults are now used verbatim when the variable is unset; setting `PYAGENT_BASH_BLOCKED_SUBSTRINGS` still replaces the whole list (with each fragment trimmed), as documented. `PYAGENT_BASH_READONLY_PREFIXES` received the same unset-variable treatment for consistency.

## [0.18.5] - 2026-12-21

### Added

- Added `ARCHITECTURE.md`, `STABILITY.md`, and `SECURITY.md` to define the stable core, public compatibility surfaces, deployment trust model, and private vulnerability-reporting process.
- Added this curated changelog with recent release backfill.
- Added GitHub Actions validation for Python 3.10–3.12, browser typecheck/tests/build, packaged browser assets, sdist/wheel builds, and an installed-wheel CLI/client smoke test.
- Added contributor, manual release, and pull-request checklist guidance covering compatibility review, security boundaries, validation, and changelog entries.

### Changed

- Linked the README and repository agent instructions to the architecture, stability, security, and changelog policies. No runtime behavior changed.
- Made the complete Python test suite and frontend checks the canonical local validation commands. CI remains validation-only: it does not publish packages, create tags, or change the version.

### Fixed

- Declared the direct `httpx` runtime dependency so a clean wheel install can start the CLI even when no other package happens to install `httpx` transitively.
- Improved per-run MCP credential redaction for `mcp_auth` headers sent to MCP endpoints so short, non-secret values no longer corrupt tool output. Previously, a header such as `Workspace-Id: 1` replaced every `1` in tool results with `********`, breaking IDs the model needed for its next call. Header values shorter than 8 characters are no longer redacted; longer values, including bearer tokens with and without their scheme, are still redacted.

## [0.18.4] - 2026-12-15

### Added

- Added optional shared bearer-token authentication for `pyagent serve` through `PYAGENT_SERVER_API_KEY`, including browser and Python-client support.
- Added per-run HTTP MCP authentication through `mcp_auth` on all four execution routes and named-agent validation.
- Added isolated, ephemeral MCP sessions for per-run credentials, including required-auth server semantics and per-user tool discovery.

### Security

- Kept the HTTP server unauthenticated when no key is configured, while making the trusted-environment requirement explicit.
- Added targeted redaction for per-run MCP credentials in tool output and errors; credentials are not intentionally persisted or emitted in API/SSE/log records.

## [0.18.3] - 2026-12-03

### Added

- Added profile-level `thinking` controls (`off`, `auto`, `low`, `medium`, `high`) for supported Ollama, Chat Completions, and Responses backends.
- Added reasoning display to the TUI, CLI (`--show-thinking`), browser UI, HTTP API/SSE, Python client, and run logs.

### Changed

- Kept reasoning separate from assistant answer content and model-visible conversation history so it is not replayed on later turns or restored as conversation content.

## [0.18.2] - 2026-12-02

### Changed

- Improved browser UI navigation and the management workflows for profiles, agents, MCP servers, and resources.
- Improved browser-side MCP configuration editing and validation.

## [0.18.1] - 2026-12-02

### Fixed

- Corrected browser UI handling of per-server MCP tools and saved-checkpoint resumption.

### Changed

- Refined browser agent configuration, tool selection, and model-selection workflows.

## [0.18.0] - 2026-12-01

### Added

- Added Agent Skills (`SKILL.md`) discovery, bounded catalog rendering, on-demand `activate_skill` activation, scoped user/project IDs, and resource listing.
- Added skill installation and management through the CLI/API resource surfaces.
- Added activation metadata and compaction protection for activated skill content.

### Changed

- Migrated bundled skills to the Agent Skills directory layout.

### Removed

- Stopped discovering legacy flat `*.md` and `*.skill` files as skills. Migrate them to `<name>/SKILL.md` directories with frontmatter.

## [0.17.4] - 2026-11-30

### Changed

- Expanded and refined the built-in file discovery, search, read, write, append, and edit tools, including their limits and result behavior.

## [0.17.3] - 2026-11-28

### Added

- Added normalized generation parameters for profiles, agent definitions, TUI/CLI overrides, and API/Python-client runs.
- Added per-key generation merging, backend-specific mapping/filtering, provider-specific `extra` parameters, and unlimited/output-token handling.

## [0.17.2] - 2026-11-24

### Added

- Added the unified scripting-oriented CLI with stable exit codes, `--json` envelopes, stdout/stderr separation, and streaming output.
- Added shared CLI/API report shapes for profiles, tools, MCP servers, and sessions.

## [0.17.1] - 2026-11-24

### Added

- Added opt-in context compaction with old-tool-output pruning, model-generated summaries, and an explicit hard-limit backstop.
- Added `/compact`, context inspection, and compaction records in run logs.

## [0.17.0] - 2026-11-24

### Added

- Added first-class Model Context Protocol support with stdio and Streamable HTTP transports, namespaced MCP tools, connection management, and CLI/TUI/API management surfaces.
- Added MCP configuration validation, `${VAR}` expansion, targeted secret redaction, and server-specific diagnostics.

## [0.16.0] - 2026-11-03

### Added

- Added opt-in per-run JSONL lifecycle logs with versioned records and completed-run checkpoints.
- Added saved-checkpoint discovery and conversation resumption in the TUI, CLI, HTTP API, and Python client.
- Added explicit parent-run ancestry without inferring relationships between unrelated API requests.

### Fixed

- Fixed logging lifecycle issues and clarified log naming/configuration behavior.

## Earlier release milestones

The following is a compact summary of pre-0.16.0 history rather than a complete release-by-release reconstruction:

- **0.15.x:** added agent orchestration, agents in the TUI, and streaming/UI refinements.
- **0.14.0:** introduced agent orchestration.
- **0.13.0:** added OpenAI Responses API support.
- **0.12.0:** expanded HTTP server and Python-client capabilities.
- **0.11.x:** added extensions, prompt management, additional tool/profile CLI workflows, and context-preservation improvements.
- **0.10.0:** revised the external-tool calling contract.
- **0.9.x:** refined skill behavior and defaults.
- **0.8.x:** added tool/profile management commands and the ability to disable the built-in tool set.
- **0.7.x:** added the browser interface and CLI skill/tool management.
- **0.6.x:** added HTTP server capabilities and message-oriented API responses.
- **0.5.x:** added skill load/unload/list workflows, `--version`, and one-shot `--skills` handling.
- **0.4.x:** added logging and custom HTTP transport options.
- **0.3.x:** added single-prompt command-line execution.
- **0.2.x:** moved to `profiles.json` and introduced the slash-command registry.
- **0.1.x:** established the initial Textual TUI, OpenAI SDK integration, tool controls, file-based system prompt, and persistent user skills.