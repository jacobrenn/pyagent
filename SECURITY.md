# Security policy

## Reporting a vulnerability

Please report suspected vulnerabilities privately by email:

**[datascience@aisquared.ai](mailto:datascience@aisquared.ai)**

Do not open a public issue for an undisclosed vulnerability. Include, where possible:

- The affected PyAgent version or commit.
- Operating system and Python version.
- The affected surface: TUI, CLI, HTTP API, browser UI, tools, MCP, extensions, logging, or resume.
- Reproduction steps and a minimal proof of concept.
- Security impact and any required preconditions.
- Relevant logs with credentials and private content removed.

Please do not include real API keys, bearer tokens, private user data, or third-party secrets in a report. There is no guaranteed response-time or remediation SLA, but reports will be assessed and handled as capacity permits. Security fixes are recorded in [CHANGELOG.md](CHANGELOG.md).

At this pre-1.0 stage, fixes target the current release line. Users on older versions may be asked to upgrade or test against the latest release.

## Deployment model

PyAgent is **local-first and single-user**. It is not a multi-tenant service, and multi-tenant isolation is not a current goal.

The HTTP API is intended for trusted environments unless authentication and network controls are configured. `PYAGENT_SERVER_API_KEY` adds a shared bearer-token check, but it does not provide:

- Individual user identity or authorization scopes.
- TLS, rate limiting, or network-level access control.
- Workspace-root confinement for arbitrary API runs.
- Isolation between callers that share the key.
- A sandbox around tools, extensions, or MCP servers.

Do not expose an unauthenticated server to untrusted networks or users. A deployment beyond trusted localhost or a trusted private environment needs an appropriate TLS/reverse-proxy and access-control design.

## Execution trust boundaries

The following execute with the invoking user's privileges and must be treated as trusted code or services:

- Shell commands run through `bash`.
- Built-in file operations within their configured behavior and workspace rules.
- External UV-script tools under the user tool directory.
- Extensions and their colocated tools.
- stdio MCP servers.
- Remote MCP endpoints, which also receive whatever data and credentials are sent to them.

PyAgent enforces selected limits such as timeouts, output bounds, path checks, and shell policy. Those controls are not a general-purpose sandbox. Resumed file tools are workspace-bound, but bash and custom tools are not a security boundary.

Project `AGENTS.md` files and project skills are auto-trusted for the current workspace. Review them before working in an untrusted repository. Project-local MCP configuration is deliberately not auto-discovered.

## Data and credentials

- Run logging is **off by default**. Logs can contain prompts, source code, instructions, tool output, and prior history; protect them accordingly.
- HTTP checkpoint browsing/resumption is separately **off by default** through `PYAGENT_SESSION_API`. That opt-in is not authentication.
- API keys, bearer credentials, and MCP credentials should use environment indirection where supported.
- Runtime metadata and targeted API/TUI views redact known credential fields, but arbitrary prompt/tool content is not guaranteed to be secret-free.
- Per-run MCP HTTP credentials are held in memory for that run and are never intentionally written to logs, checkpoints, SSE, API responses, or disk.
- Browser-originated runs use static MCP configuration; per-run MCP credentials are for explicit server-to-server API callers.
- Browser conversation history is local to the browser unless a checkpoint is explicitly imported or resumed.

## Security review expectations

Changes affecting authentication, path handling, archive extraction, shell policy, tool/extension loading, MCP credentials, logging, checkpoint validation, or resume permissions need:

1. A threat-model and trust-boundary review.
2. Tests for both allowed and denied behavior.
3. Confirmation that secrets are absent from logs, errors, responses, and persisted metadata.
4. Documentation and a changelog entry.
5. Migration notes if existing safe workflows are affected.

A compatibility-preserving feature must not silently expand these trust boundaries. See [STABILITY.md](STABILITY.md) for the overhaul review process.