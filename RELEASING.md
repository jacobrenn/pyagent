# Release process

PyAgent releases are **manual**. GitHub Actions validates code but does not publish packages, create release tags, upload release assets, or modify `pyproject.toml`.

Version 1.0.0 is a future milestone. Follow the pre-1.0 rules in [STABILITY.md](STABILITY.md) until the 1.0 release gate is explicitly approved.

## Release prerequisites

Before preparing a release:

- `main` is green in CI, including all Python versions, Browser UI, and Distribution smoke test.
- The change set has been reviewed for compatibility and security impact.
- `CHANGELOG.md` has complete `Unreleased` notes and migration guidance where needed.
- README and other user documentation match the behavior being released.
- Frontend source and `pyagent/webui/dist/` are in sync.
- No known release-blocking data-loss or security issue remains.

## Choose the version

Use [STABILITY.md](STABILITY.md), not the size of the diff, to select the version:

- Pre-1.0 patch: compatible fixes and maintenance.
- Pre-1.0 minor: compatible features or an explicitly approved exceptional breaking change.
- Post-1.0: patch for fixes, minor for compatible features/deprecations, major for incompatible changes.

Schema versions are independent and must not be changed merely because the package version changes.

## Prepare the release commit

1. Move the relevant `Unreleased` entries into a new version/date heading in `CHANGELOG.md`.
2. Leave an empty `Unreleased` section for subsequent work.
3. Update the single package version in `pyproject.toml`.
4. Do not change `web/package.json` merely to match the Python package; the private frontend package has its own development version.
5. Review the complete diff and run the local validation from [CONTRIBUTING.md](CONTRIBUTING.md).
6. Commit the release preparation on `main` or through the repository's approved release PR process.

The version must not be changed in ordinary feature PRs.

## Validate artifacts

From a clean checkout of the release commit:

```bash
python -m pip install --upgrade pip
python -m pip install build
python -m build
```

Confirm that:

- Exactly one sdist and one wheel are produced for the intended version.
- The wheel metadata version matches `pyproject.toml`.
- The wheel declares direct runtime dependencies, including `httpx`.
- `pyagent/webui/dist/index.html` and hashed assets are present in the wheel.
- The wheel installs into a clean environment without Node.js.
- `pyagent version --json` reports the intended version.
- `PyAgentClient` and the public response types import successfully.

CI performs these checks for validation. Local artifacts should still be inspected before a maintainer publishes anything.

## Tag and publish manually

After the release commit is merged and validated, a maintainer with the appropriate repository and package-index permissions should:

1. Create an annotated `vX.Y.Z` tag whose name exactly matches the `pyproject.toml` version.
2. Push the tag through the approved repository process.
3. Create the GitHub release using the curated changelog section, not an unfiltered commit list.
4. Publish the validated artifacts through the approved package distribution process.
5. Verify the published package in a clean environment.

No GitHub Actions workflow in this repository performs those publication steps. Do not add publication credentials or automatic tagging without a separate security and release-process review.

The historical changelog backfill predates the introduction of release tags, so older version headings do not imply that corresponding tags currently exist.

## After release

- Confirm the package index, GitHub release, tag, and changelog agree.
- Announce any migration or security notes with the release.
- Monitor issues for regressions and record fixes under `Unreleased`.
- For a security release, follow the private coordination guidance in [SECURITY.md](SECURITY.md) and publish only the information safe for public disclosure.

## Future 1.0.0

Do not treat 1.0.0 as a routine version bump. Before that release, satisfy the release gate in [STABILITY.md](STABILITY.md#release-gate-for-the-future-100), complete a release-candidate review, and explicitly approve the long-term compatibility commitment.