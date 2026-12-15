## Summary

<!-- What changed, and why? Keep the scope focused. -->

## Compatibility and security

- [ ] This does not change a stable core invariant, or the required overhaul review is linked below.
- [ ] Public CLI/API/SSE/schema/tool/extension contract impacts are described below.
- [ ] Authentication, tool execution, filesystem, MCP, logging, resume, and other trust boundaries are unchanged or explicitly reviewed.
- [ ] Migration or rollback notes are included when needed.

<!-- Describe impacts, or write "None". Link an architecture/security review for overhaul-only changes. -->

## Validation

- [ ] `python -m py_compile pyagent/*.py test*.py`
- [ ] `python -m unittest -v`
- [ ] Frontend checks (`npm run typecheck`, `npm test`, `npm run build`) when applicable
- [ ] Generated `pyagent/webui/dist/` assets are committed when frontend sources changed
- [ ] Packaging/dependency changes were checked with a clean wheel install

## Documentation and release notes

- [ ] Relevant README/AGENTS/architecture/stability/security documentation is updated.
- [ ] `CHANGELOG.md` is updated under `Unreleased`, or this PR has no user-visible effect.
- [ ] The package version was not changed unless this is explicit release preparation.

## Additional notes

<!-- Risks, follow-up work, screenshots, or reviewer guidance. -->