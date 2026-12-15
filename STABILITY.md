# Stability and compatibility policy

## Status

PyAgent is currently **pre-1.0**. The immediate goal is to make the existing architecture and public behavior predictable while continuing to improve the implementation.

**Version 1.0.0 is not being released as part of this stabilization work.** It remains a future milestone. Once 1.0.0 is released, the full Semantic Versioning compatibility guarantee described below takes effect.

The key words **stable core**, **public contract**, **compatible**, **deprecated**, and **overhaul-only** have the following meanings:

- **Stable core:** an architectural invariant in [ARCHITECTURE.md](ARCHITECTURE.md) that should survive ordinary feature work.
- **Public contract:** behavior that users, scripts, extensions, or API clients may reasonably depend on.
- **Compatible:** existing valid inputs and reasonable client behavior continue to work without migration.
- **Deprecated:** still supported, but scheduled for removal and documented with a replacement.
- **Overhaul-only:** a change requiring a dedicated architecture/security review, migration plan, and versioning decision.

## Deployment assumptions

The supported design center is:

- Local-first, single-user operation.
- User-owned configuration, tools, extensions, logs, and workspaces.
- HTTP APIs used in trusted environments unless authentication and network controls are configured.
- No multi-tenant isolation, per-user authorization model, or hostile-code sandbox.

The optional HTTP bearer key is a lightweight access gate. It does not add user identity, authorization scopes, TLS, or rate limiting. See [SECURITY.md](SECURITY.md).

## Public compatibility surfaces

| Surface | Compatibility expectation |
| --- | --- |
| CLI commands and flags | Documented commands, arguments, and exit codes (`0`, `1`, `2`, `130`) are stable; additions are compatible |
| CLI output | stdout/stderr separation and the `--json` envelope are stable; `error.code` is stable; human formatting and `error.message` may change |
| CLI streaming | Documented event types and terminal behavior are stable; additive fields must be ignorable |
| HTTP API | Documented routes, status codes, request semantics, and response fields are stable; additive optional fields/endpoints are compatible |
| SSE | `schema_version`, run identity, sequencing, heartbeat tolerance, and one terminal `done` or `error` are stable |
| Python package | Exported client/response types and documented client/Agent lifecycle behavior are stable; private module helpers are not |
| Configuration | Documented environment variables, profile fields, generation/thinking semantics, and user-directory behavior are stable |
| Persisted formats | Agent-definition, MCP, run-log, and SSE schemas follow their explicit versions; unsupported versions fail safely |
| Tools | Built-in tool names/argument semantics, external `describe`/`invoke`, MCP naming, precedence, and allowlist behavior are stable |
| TUI | Documented slash commands and keybindings should not change silently; layout and presentation may evolve |
| Extensions | Documented event names, payload/return semantics, load order, fault isolation, and `ctx` surface are stable |
| Browser UI | API behavior and documented workflow/security semantics are stable; visual layout and component structure are not |

Clients should ignore unknown additive JSON fields. Servers must not require new fields from older clients without a versioned migration.

## Versioning rules

Package versions and schema versions are related but not interchangeable. A package release may support several schema versions.

### During the remaining 0.x series

- **Patch release:** backward-compatible bug fixes, security fixes, documentation, and internal maintenance.
- **Minor release:** backward-compatible features and any exceptional breaking change that cannot reasonably wait for 1.0.
- Every exceptional breaking change requires a changelog entry, migration guidance, and explicit reviewer approval.
- Features should no longer be released as patch-only changes merely because the major version is zero.

### From 1.0.0 onward

- **Patch:** backward-compatible fixes only.
- **Minor:** backward-compatible functionality and deprecations.
- **Major:** removals, incompatible semantic changes, or overhaul-only architecture changes.

A security fix may need to change unsafe behavior quickly. Where practical, provide a compatibility switch or migration path. Where that is impossible, document the risk and required action prominently in the changelog and release notes.

## Defaults and security-sensitive behavior

A change to a default can be breaking even when no function signature changes. In particular, review changes to:

- Tool availability, shell policy, or workspace restrictions.
- Logging, session API, MCP discovery, or server-authentication defaults.
- Skill trust, extension loading, or credential handling.
- Profile resolution, generation defaults, context budgets, or compaction.
- Resume permissions or historical-data exposure.

Security controls must not be weakened as an incidental part of an unrelated change. Stronger defaults that can disrupt existing workflows still require migration notes.

## Deprecation policy

Where security and feasibility permit:

1. Mark the old behavior deprecated in documentation and runtime output when practical.
2. Name the replacement and migration path.
3. Keep it working for at least one minor release.
4. Record the deprecation and eventual removal in `CHANGELOG.md`.

Emergency security fixes and removal of behavior that cannot safely remain available are exceptions; explain the exception rather than silently bypassing it.

## Schema and migration rules

- Never reinterpret an existing schema version incompatibly.
- Additive optional fields must have safe defaults when read by older supported code where practical.
- Unsupported future versions must be rejected safely, not partially applied.
- Readers must preserve size, depth, count, and path-safety limits.
- A breaking schema change needs a new version, migration/rollback guidance, and fixtures for every supported source version.
- Resume must never invent missing tool results or rewrite the source checkpoint.

## Change categories

### Ordinary compatible change

Examples: a new optional profile field, a new tool, a new CLI subcommand, an additive API response field, or an internal refactor.

Required: tests, user documentation, and a changelog entry when user-visible.

### Public-contract change

Examples: changing CLI JSON, API status semantics, SSE event behavior, tool arguments, extension return fields, or profile resolution.

Required: compatibility review, contract tests, migration analysis, documentation, and changelog entry.

### Overhaul-only change

Examples: those listed in [ARCHITECTURE.md](ARCHITECTURE.md#changes-that-require-an-overhaul-review).

Required before implementation:

1. A short architecture proposal describing why compatible evolution is insufficient.
2. Threat model and data-loss analysis.
3. Compatibility, migration, and rollback strategy.
4. Golden fixtures for current supported behavior.
5. Explicit package/schema versioning decision.
6. Maintainer approval and a staged rollout plan.

## Supported releases

At this pre-1.0 stage, fixes target the latest release on the current minor line. Users on older versions may be asked to upgrade before a fix can be supplied. The project does not currently promise long-term support branches.

## Release gate for the future 1.0.0

Before declaring 1.0.0, the project should have:

- CI-required Python and frontend tests.
- Clean wheel/sdist installation and packaged-asset checks.
- Contract fixtures for CLI, API/SSE, schemas, logging/resume, and credential handling.
- An approved support/deprecation policy and current changelog.
- No known unresolved release-blocking security or data-loss defects.
- A successful release-candidate period with documented migration concerns.

Until those conditions are met, stabilization releases remain in the 0.x series.