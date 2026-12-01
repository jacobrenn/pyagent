from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .user_runtime import (
    resolve_user_dir,
    user_agents_file,
)
from .skills import (  # noqa: F401  (re-exported for backwards compatibility)
    PROJECT_SCOPE as PROJECT_SKILL_SCOPE,
    USER_SCOPE as USER_SKILL_SCOPE,
    AvailableSkill,
    SkillDiscovery,
    build_skill_catalog,
    discover_skills,
    list_available_skills,
    resolve_available_skill,
)

MAX_PROJECT_CONTEXT_FILE_CHARS = 12_000
MAX_PROJECT_CONTEXT_TOTAL_CHARS = 30_000
MAX_USER_GLOBAL_CONTEXT_TOTAL_CHARS = 15_000

GLOBAL_SCOPE = "global"
PROJECT_SCOPE = "project"


@dataclass(frozen=True, slots=True)
class ContextSource:
    """A single instruction file loaded into the system prompt."""

    scope: str
    path: Path
    label: str

    def display_path(self) -> str:
        return self.label


def _unique_paths(paths: Iterable[Path]) -> list[Path]:
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in paths:
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        unique.append(resolved)
    return unique


def discover_project_instruction_files(cwd: str | Path) -> list[Path]:
    """Return project files that load into the system prompt by default.

    Project-local skills are intentionally excluded. They are announced in
    the skill catalog and loaded on demand via the ``activate_skill`` tool.
    """
    base = Path(cwd).resolve()
    agents_file = base / "AGENTS.md"
    return [agents_file.resolve()] if agents_file.is_file() else []


def discover_user_global_instruction_files(user_dir: str | Path | None = None) -> list[Path]:
    base = (
        Path(user_dir).expanduser().resolve()
        if user_dir is not None
        else resolve_user_dir()
    )
    agents_file = user_agents_file(base)
    return [agents_file.resolve()] if agents_file.is_file() else []


def _truncate_content(text: str, max_chars: int) -> tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    omitted = len(text) - max_chars
    return f"{text[:max_chars]}\n\n[truncated {omitted} characters]", True


def _label_for(path: Path, scope: str, base: Path) -> str:
    try:
        relative = path.relative_to(base).as_posix()
    except ValueError:
        relative = path.name
    if scope == GLOBAL_SCOPE:
        return f"~/.pyagent/{relative}"
    return relative


def _render_section(
    *,
    files: Iterable[Path],
    scope: str,
    base: Path,
    budget: int,
    section_heading: str,
    section_intro: str,
) -> tuple[str, list[ContextSource], int]:
    files = list(files)
    if not files:
        return "", [], 0

    total_chars = 0
    sources: list[ContextSource] = []
    body: list[str] = [f"# {section_heading}", section_intro]

    truncated_section = False
    for path in files:
        label = _label_for(path, scope, base)
        try:
            raw_text = path.read_text(encoding="utf-8")
        except OSError as exc:
            body.append(f"## {label}\n\n[unreadable: {exc}]")
            sources.append(ContextSource(scope=scope, path=path, label=label))
            continue
        except UnicodeDecodeError as exc:
            body.append(f"## {label}\n\n[unreadable: {exc}]")
            sources.append(ContextSource(scope=scope, path=path, label=label))
            continue

        remaining = budget - total_chars
        if remaining <= 0:
            truncated_section = True
            break

        per_file_limit = min(MAX_PROJECT_CONTEXT_FILE_CHARS, remaining)
        content, truncated = _truncate_content(
            raw_text.strip(), per_file_limit)
        body.append(f"## {label}\n\n{content if content else '[empty file]'}")
        total_chars += len(content)
        sources.append(ContextSource(scope=scope, path=path, label=label))

        if truncated and per_file_limit == remaining:
            truncated_section = True
            break

    if truncated_section:
        body.append(
            f"\nAdditional {scope} instruction files were omitted because the {scope} "
            "context budget was reached."
        )

    return "\n\n".join(body), sources, total_chars


def _split_loaded_skill_paths(
    skill_refs: Iterable[str | Path],
    *,
    cwd: Path,
    user_dir: Path,
) -> tuple[list[Path], list[Path]]:
    user_skill_paths: list[Path] = []
    project_skill_paths: list[Path] = []

    for skill_ref in skill_refs:
        if isinstance(skill_ref, Path):
            resolved = skill_ref.expanduser().resolve()
            if not resolved.is_file():
                continue
            try:
                resolved.relative_to(cwd)
            except ValueError:
                user_skill_paths.append(resolved)
            else:
                project_skill_paths.append(resolved)
            continue

        skill = resolve_available_skill(str(skill_ref), cwd, user_dir=user_dir)
        if skill is None:
            continue
        if skill.scope == USER_SKILL_SCOPE:
            user_skill_paths.append(skill.path)
        else:
            project_skill_paths.append(skill.path)

    return _unique_paths(user_skill_paths), _unique_paths(project_skill_paths)


def load_full_context(
    cwd: str | Path,
    *,
    user_dir: str | Path | None = None,
    loaded_user_skills: Iterable[str | Path] | None = None,
) -> tuple[str, list[ContextSource]]:
    """Load always-on instructions plus the available-skills catalog.

    Startup context includes ``~/.pyagent/AGENTS.md`` and project ``AGENTS.md``
    by default. Skills are *not* inlined here: instead, an ``<available_skills>``
    catalog is appended so the model can activate a skill on demand via the
    ``activate_skill`` tool. Skills listed in ``loaded_user_skills`` (kept as
    the parameter name for compatibility) are eagerly inlined into the system
    prompt and excluded from the catalog.
    """
    project_base = Path(cwd).resolve()
    resolved_user_dir = (
        Path(user_dir).expanduser().resolve()
        if user_dir is not None
        else resolve_user_dir()
    )

    sections: list[str] = []
    sources: list[ContextSource] = []

    loaded_user_skill_paths, loaded_project_skill_paths = _split_loaded_skill_paths(
        loaded_user_skills or [], cwd=project_base, user_dir=resolved_user_dir
    )

    global_files = _unique_paths(
        [*discover_user_global_instruction_files(
            resolved_user_dir), *loaded_user_skill_paths]
    )
    global_text, global_sources, _ = _render_section(
        files=global_files,
        scope=GLOBAL_SCOPE,
        base=resolved_user_dir,
        budget=MAX_USER_GLOBAL_CONTEXT_TOTAL_CHARS,
        section_heading="User-global instructions",
        section_intro=(
            "User-global instructions live under `~/.pyagent/` and apply to "
            "PyAgent sessions for this user. `~/.pyagent/AGENTS.md` loads by "
            "default; user skills load into the system prompt only when "
            "explicitly loaded. Project-specific instructions, when present, "
            "layer on top and may override these defaults."
        ),
    )
    if global_text:
        sections.append(global_text)
        sources.extend(global_sources)

    project_files = _unique_paths(
        [*discover_project_instruction_files(project_base),
         *loaded_project_skill_paths]
    )
    project_text, project_sources, _ = _render_section(
        files=project_files,
        scope=PROJECT_SCOPE,
        base=project_base,
        budget=MAX_PROJECT_CONTEXT_TOTAL_CHARS,
        section_heading="Project-specific instructions",
        section_intro=(
            "Project-specific instructions are loaded from `AGENTS.md` and any "
            "project skills explicitly loaded into the current session."
        ),
    )
    if project_text:
        sections.append(project_text)
        sources.extend(project_sources)

    available = list_available_skills(project_base, user_dir=resolved_user_dir)
    catalog = build_skill_catalog(
        available,
        exclude_paths={*loaded_user_skill_paths, *loaded_project_skill_paths},
    )
    if catalog:
        sections.append(catalog)

    if not sections:
        return "", []

    return "\n\n".join(sections), sources


def load_project_context(
    cwd: str | Path,
    *,
    user_dir: str | Path | None = None,
    loaded_user_skills: Iterable[str | Path] | None = None,
) -> tuple[str, list[str]]:
    """Compatibility shim that returns ``(text, [labelled paths])``."""
    text, sources = load_full_context(
        cwd,
        user_dir=user_dir,
        loaded_user_skills=loaded_user_skills,
    )
    return text, [source.label for source in sources]
