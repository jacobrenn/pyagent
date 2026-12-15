# Contributing to PyAgent

PyAgent is intentionally lightweight. Prefer small, reviewable changes that preserve the stable core and public contracts described in [ARCHITECTURE.md](ARCHITECTURE.md) and [STABILITY.md](STABILITY.md).

## Before changing code

1. Identify the user-facing surface affected, if any.
2. Check whether the change touches a stable core invariant or a compatibility surface.
3. Keep unrelated refactoring out of the same pull request.
4. For an overhaul-only change, start with the proposal process in `STABILITY.md` rather than an implementation PR.

Security-sensitive changes also need the review described in [SECURITY.md](SECURITY.md). Report vulnerabilities privately to **datascience@aisquared.ai**, not through a public issue.

## Development setup

Install the Python package and optional API dependencies in editable mode:

```bash
python -m pip install -e '.[api]'
```

Install frontend dependencies when working on the browser UI:

```bash
cd web
npm ci
```

The supported Python versions are those declared in `pyproject.toml` and exercised by CI. Node and Vite are development-only requirements; the installed Python wheel serves prebuilt browser assets.

## Local validation

For Python changes, run:

```bash
python -m py_compile pyagent/*.py test*.py
python -m unittest -v
```

For frontend changes, run from `web/`:

```bash
npm run typecheck
npm test
npm run build
```

Commit the resulting `pyagent/webui/dist/` changes with the frontend source. Do not hand-edit generated assets.

For packaging or dependency changes, also build the sdist/wheel and install the wheel into a clean environment. CI performs this automatically and verifies the packaged browser assets and installed CLI/client entry points.

## Pull request expectations

A good pull request:

- Has one clear purpose and a concise description.
- Includes tests for bug fixes and new behavior.
- Preserves streaming, cleanup, cancellation, and terminal-event semantics.
- Keeps provider-specific behavior in the model-client/profile layer where practical.
- Updates user documentation when behavior changes.
- Calls out compatibility, security, migration, and data-loss implications.
- Does not include secrets, local profiles, logs, or generated caches.
- Does not change the package version unless the PR is explicitly release preparation.

Use the pull request template as a checklist. CI must pass before merge. Repository administrators should require the Python matrix, Browser UI, and Distribution smoke test jobs, plus at least one review, through branch protection.

## Documentation and changelog

Update the relevant document in the same PR:

- `README.md` for user-facing behavior, commands, configuration, and workflows.
- `AGENTS.md` for repository-specific agent guidance.
- `ARCHITECTURE.md` for approved stable-core changes.
- `STABILITY.md` for compatibility or release-policy changes.
- `SECURITY.md` for trust-boundary or reporting changes.
- `CHANGELOG.md` for user-visible additions, changes, deprecations, removals, fixes, and security updates.

Add changelog entries under `## [Unreleased]` in the appropriate category:

```markdown
### Added
- A concise description of the new capability.

### Fixed
- The user-visible defect and the behavior now provided.
```

Write entries for users, not as a commit log. Mention migration steps and compatibility impacts directly. Security fixes always require an entry.

A changelog entry may be omitted for typo-only documentation, test-only changes, or internal refactors with no user-visible effect. When in doubt, include one.

## Review categories

### Ordinary change

Internal implementation or additive behavior that preserves the public contracts. Include normal tests, docs, and a changelog entry when user-visible.

### Public-contract change

Changes to CLI JSON, API/SSE behavior, profile resolution, tool semantics, persisted formats, or extension contracts. Include contract-focused tests and a compatibility/migration analysis.

### Overhaul-only change

Changes to stable core invariants or the deployment trust model. Do not merge these as incidental refactors. Follow the proposal, security review, fixture, migration, and versioning requirements in [STABILITY.md](STABILITY.md).

## Releases

Releases are prepared and published manually by a maintainer. CI never publishes packages, creates tags, or changes the version. See [RELEASING.md](RELEASING.md).