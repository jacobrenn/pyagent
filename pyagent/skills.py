"""Agent Skills support (https://agentskills.io).

A *skill* is a directory containing a ``SKILL.md`` file: YAML frontmatter
(``name`` + ``description`` are required) followed by Markdown instructions.
Optional sibling paths (``scripts/``, ``references/``, ``assets/``) hold
supporting files that are loaded on demand.

This module implements the client side of the Agent Skills specification:

Discovery
    ``<cwd>/.pyagent/skills/<name>/SKILL.md`` (project, PyAgent-native),
    ``<cwd>/.agents/skills/<name>/SKILL.md`` (project, cross-client),
    ``<cwd>/skills/<name>/SKILL.md`` (project, plain layout),
    ``~/.pyagent/skills/<name>/SKILL.md`` (user, PyAgent-native),
    ``~/.agents/skills/<name>/SKILL.md`` (user, cross-client).
    Project skills override user skills of the same name for unscoped
    resolution; within one scope, earlier roots win (PyAgent-native first,
    then cross-client). Both occurrences remain addressable via scoped IDs
    (``user:<name>`` / ``project:<name>``).

Disclosure
    ``build_skill_catalog`` renders the ``<available_skills>`` XML block used
    in the system prompt. The catalog is omitted entirely when no skills are
    available.

Activation
    ``activate_skill`` (a built-in tool) returns the skill body wrapped in
    ``<skill_content name="...">`` plus a bounded listing of bundled files.
    Activations are deduplicated per session.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import yaml

from .user_runtime import resolve_user_dir, user_skills_dir

SKILL_FILENAME = "SKILL.md"

MAX_SKILL_NAME_CHARS = 64
MAX_DESCRIPTION_CHARS = 1024
MAX_COMPATIBILITY_CHARS = 500
MAX_SKILL_FILE_BYTES = 512 * 1024
MAX_SKILL_BODY_CHARS = 100_000
MAX_SKILLS_PER_ROOT = 500
MAX_CATALOG_CHARS = 12_000
CATALOG_DESCRIPTION_CHARS = 300
MAX_RESOURCE_ENTRIES = 50
MAX_RESOURCE_DEPTH = 4
MAX_PREVIEW_CHARS = 180

USER_SCOPE = "user"
PROJECT_SCOPE = "project"
_SCOPES = (USER_SCOPE, PROJECT_SCOPE)

_NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
SKILL_NAME_RE = _NAME_RE  # public for install-time validation

# Environment variable overriding the cross-client skills directory
# (defaults to ``~/.agents/skills``).
AGENTS_SKILLS_ENV = "PYAGENT_AGENTS_DIR"


class SkillError(ValueError):
    """Raised when a skill source is invalid."""


@dataclass(frozen=True)
class AvailableSkill:
    """A discovered skill directory.

    ``error`` is set only for entries surfaced by ``include_invalid=True``
    discovery; those skills are excluded from activation and the catalog.
    ``diagnostics`` carries non-fatal warnings (e.g. name/description style
    issues) for everything else.
    """

    scope: str
    name: str
    path: Path  # absolute path to SKILL.md
    description: str
    base_dir: Path
    license: str | None = None
    compatibility: str | None = None
    metadata: dict[str, str] = field(default_factory=dict)
    allowed_tools: str | None = None
    trust: str = "user"  # "user" | "project-auto"
    diagnostics: tuple[str, ...] = ()
    error: str | None = None

    @property
    def id(self) -> str:
        return f"{self.scope}:{self.name}"

    # Backwards-compatible display helpers.
    @property
    def label(self) -> str:
        return self.name

    @property
    def title(self) -> str:
        return self.name

    @property
    def preview(self) -> str:
        text = " ".join(self.description.split())
        if len(text) > MAX_PREVIEW_CHARS:
            return f"{text[:MAX_PREVIEW_CHARS]}..."
        return text


@dataclass(frozen=True)
class SkillDiscovery:
    skills: tuple[AvailableSkill, ...]
    diagnostics: tuple[str, ...]


# ---------------------------------------------------------------------------
# Frontmatter parsing
# ---------------------------------------------------------------------------

def split_frontmatter(text: str) -> tuple[str | None, str]:
    """Split a SKILL.md document into (frontmatter, body).

    Returns ``(None, text)`` when there is no leading YAML frontmatter block.
    """
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return None, text
    for index in range(1, len(lines)):
        if lines[index].strip() in ("---", "..."):
            return "".join(lines[1:index]), "".join(lines[index + 1:]).strip()
    return None, text


def _rescue_frontmatter(raw: str) -> str | None:
    """Quote values containing ``:`` so YAML can parse them.

    Handles the most common authoring mistake (``description: do X: when Y``)
    without changing semantics for valid documents.
    """
    rescued: list[str] = []
    changed = False
    for line in raw.splitlines():
        match = re.match(r"^(\s*[A-Za-z0-9_-]+:)\s+(\S.*)$", line)
        if match:
            key, value = match.group(1), match.group(2)
            if ": " in value and not value.startswith(
                    ("\"", "'", "[", "{", "|", ">")):
                escaped = value.replace("\\", "\\\\").replace('"', '\\"')
                line = f'{key} "{escaped}"'
                changed = True
        rescued.append(line)
    return "\n".join(rescued) if changed else None


def parse_frontmatter(raw: str) -> dict[str, Any]:
    """Parse YAML frontmatter leniently. Raises SkillError on failure."""
    try:
        data = yaml.safe_load(raw)
    except yaml.YAMLError:
        rescued = _rescue_frontmatter(raw)
        if rescued is None:
            raise SkillError("frontmatter is not valid YAML")
        try:
            data = yaml.safe_load(rescued)
        except yaml.YAMLError as exc:
            raise SkillError(f"frontmatter is not valid YAML ({exc})") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise SkillError("frontmatter must be a mapping of keys to values")
    return data


def _validate_name(name: str) -> list[str]:
    diagnostics: list[str] = []
    if len(name) > MAX_SKILL_NAME_CHARS:
        diagnostics.append(
            f"name {name!r} exceeds {MAX_SKILL_NAME_CHARS} characters")
    if not _NAME_RE.match(name):
        diagnostics.append(
            f"name {name!r} should use lowercase letters, digits and single "
            "hyphens (e.g. 'pdf-processing')")
    return diagnostics


def parse_skill_document(
    text: str,
    *,
    fallback_name: str | None = None,
    origin: str = "SKILL.md",
) -> tuple[dict[str, Any], str]:
    """Parse and validate a SKILL.md document.

    Returns ``(fields, body)`` where fields carries normalized values:
    ``name``, ``description``, ``license``, ``compatibility``, ``metadata``,
    ``allowed_tools`` and ``diagnostics`` (list[str]).

    Raises :class:`SkillError` when the skill cannot be loaded at all
    (missing description or unparseable frontmatter).
    """
    raw_frontmatter, body = split_frontmatter(text)
    diagnostics: list[str] = []
    if raw_frontmatter is None:
        raise SkillError(f"{origin}: no YAML frontmatter block found "
                         "(expected '---' delimiters)")
    data = parse_frontmatter(raw_frontmatter)

    name = data.get("name")
    if name is not None:
        name = str(name).strip()
    if not name:
        if fallback_name:
            name = fallback_name
            diagnostics.append(
                f"missing 'name' in frontmatter; using directory name {name!r}")
        else:
            raise SkillError(
                f"{origin}: missing required 'name' in frontmatter")
    diagnostics.extend(_validate_name(name))

    description = data.get("description")
    if description is None:
        raise SkillError(
            f"{origin}: missing required 'description' in frontmatter")
    description = " ".join(str(description).split())
    if not description:
        raise SkillError(f"{origin}: 'description' must not be empty")
    if len(description) > MAX_DESCRIPTION_CHARS:
        diagnostics.append(
            f"description truncated to {MAX_DESCRIPTION_CHARS} characters")
        description = description[:MAX_DESCRIPTION_CHARS]

    compatibility = data.get("compatibility")
    if compatibility is not None:
        compatibility = str(compatibility).strip()
        if len(compatibility) > MAX_COMPATIBILITY_CHARS:
            diagnostics.append(
                f"compatibility truncated to {MAX_COMPATIBILITY_CHARS} characters")
            compatibility = compatibility[:MAX_COMPATIBILITY_CHARS]

    license_field = data.get("license")
    license_value = str(license_field).strip(
    ) if license_field is not None else None

    metadata = data.get("metadata")
    if metadata is not None:
        if isinstance(metadata, dict):
            metadata = {str(k): str(v) for k, v in metadata.items()}
        else:
            diagnostics.append("'metadata' must be a mapping; ignoring it")
            metadata = {}
    else:
        metadata = {}

    allowed_tools = data.get("allowed-tools")
    allowed_tools = str(allowed_tools).strip(
    ) if allowed_tools is not None else None

    unknown = sorted(set(data) - {"name", "description", "license", "compatibility",
                                  "metadata", "allowed-tools"})
    if unknown:
        diagnostics.append(
            f"ignoring unknown frontmatter keys: {', '.join(unknown)}")

    fields = {
        "name": name,
        "description": description,
        "license": license_value,
        "compatibility": compatibility,
        "metadata": metadata,
        "allowed_tools": allowed_tools,
        "diagnostics": tuple(diagnostics),
    }
    return fields, body


def load_skill_file(
    skill_md: Path,
    *,
    scope: str,
    trust: str,
) -> AvailableSkill:
    """Parse a SKILL.md file into an AvailableSkill.

    Raises :class:`SkillError` when the skill is unusable.
    """
    try:
        raw = skill_md.read_bytes()
    except OSError as exc:
        raise SkillError(f"cannot read {skill_md}: {exc}") from exc
    if len(raw) > MAX_SKILL_FILE_BYTES:
        raise SkillError(
            f"{skill_md} exceeds {MAX_SKILL_FILE_BYTES} bytes; refusing to load")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SkillError(f"{skill_md} is not valid UTF-8: {exc}") from exc

    fields, _body = parse_skill_document(
        text, fallback_name=skill_md.parent.name, origin=str(skill_md))
    diagnostics = list(fields["diagnostics"])
    if fields["name"] != skill_md.parent.name:
        diagnostics.append(
            f"name {fields['name']!r} does not match directory "
            f"{skill_md.parent.name!r}")
    return AvailableSkill(
        scope=scope,
        name=fields["name"],
        path=skill_md,
        description=fields["description"],
        base_dir=skill_md.parent,
        license=fields["license"],
        compatibility=fields["compatibility"],
        metadata=fields["metadata"],
        allowed_tools=fields["allowed_tools"],
        trust=trust,
        diagnostics=tuple(diagnostics),
    )


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

def agents_skills_dir() -> Path:
    override = os.environ.get(AGENTS_SKILLS_ENV)
    if override:
        return Path(override).expanduser()
    return Path.home() / ".agents" / "skills"


def _user_roots(user_dir: str | os.PathLike[str] | None) -> list[tuple[str, Path]]:
    base = (
        Path(user_dir).expanduser().resolve()
        if user_dir is not None
        else resolve_user_dir()
    )
    return [
        ("pyagent", user_skills_dir(base)),
        ("agents", agents_skills_dir()),
    ]


def _project_roots(cwd: str | Path) -> list[tuple[str, Path]]:
    base = Path(cwd).expanduser().resolve()
    return [
        ("pyagent", base / ".pyagent" / "skills"),
        ("agents", base / ".agents" / "skills"),
        ("plain", base / "skills"),
    ]


def _scan_root(
    root: Path,
    *,
    scope: str,
    trust: str,
    include_invalid: bool,
    diagnostics: list[str],
) -> tuple[list[AvailableSkill], list[str]]:
    found: list[AvailableSkill] = []
    legacy_flat: list[Path] = []
    if not root.is_dir():
        return found, legacy_flat
    try:
        children = sorted(root.iterdir(), key=lambda p: p.name)
    except OSError as exc:
        diagnostics.append(f"{root}: cannot list directory: {exc}")
        return found, legacy_flat
    count = 0
    for child in children:
        if count >= MAX_SKILLS_PER_ROOT:
            diagnostics.append(
                f"{root}: more than {MAX_SKILLS_PER_ROOT} skills; ignoring the rest")
            break
        if child.is_file() and child.suffix in {".md", ".skill"}:
            legacy_flat.append(child)
            continue
        if not child.is_dir() or child.name.startswith("."):
            continue
        skill_md = child / SKILL_FILENAME
        if not skill_md.is_file():
            continue
        count += 1
        try:
            found.append(load_skill_file(skill_md, scope=scope, trust=trust))
        except SkillError as exc:
            if include_invalid:
                found.append(AvailableSkill(
                    scope=scope,
                    name=child.name,
                    path=skill_md,
                    description="",
                    base_dir=child,
                    trust=trust,
                    error=str(exc),
                ))
            else:
                diagnostics.append(f"{skill_md}: {exc}")
    return found, legacy_flat


def discover_skills(
    cwd: str | Path,
    *,
    user_dir: str | os.PathLike[str] | None = None,
    include_invalid: bool = False,
) -> SkillDiscovery:
    """Discover skills from all roots.

    Returns a :class:`SkillDiscovery` with the skills and human-readable
    diagnostics (shadowed duplicates, skipped invalid skills, legacy flat
    files that are no longer supported).
    """
    diagnostics: list[str] = []
    skills: list[AvailableSkill] = []

    for scope, roots in ((USER_SCOPE, _user_roots(user_dir)),
                         (PROJECT_SCOPE, _project_roots(cwd))):
        seen: dict[str, Path] = {}
        for origin, root in roots:
            found, legacy_flat = _scan_root(
                root,
                scope=scope,
                trust="project-auto" if scope == PROJECT_SCOPE else "user",
                include_invalid=include_invalid,
                diagnostics=diagnostics,
            )
            for flat in legacy_flat:
                diagnostics.append(
                    f"{flat}: flat skill files are no longer supported; "
                    f"move it to {flat.with_suffix('').name}/{SKILL_FILENAME} "
                    "with YAML frontmatter")
            for skill in found:
                existing = seen.get(skill.name)
                if existing is not None:
                    diagnostics.append(
                        f"skill '{skill.name}' at {skill.path} shadows "
                        f"{existing}; first-found root wins")
                    continue
                seen[skill.name] = skill.path
                skills.append(skill)

    skills.sort(key=lambda s: (s.scope, s.name))
    return SkillDiscovery(skills=tuple(skills), diagnostics=tuple(diagnostics))


def list_available_skills(
    cwd: str | Path,
    *,
    user_dir: str | os.PathLike[str] | None = None,
    include_invalid: bool = False,
) -> list[AvailableSkill]:
    discovery = discover_skills(cwd, user_dir=user_dir,
                                include_invalid=include_invalid)
    return list(discovery.skills)


def resolve_available_skill(
    skill_name: str,
    cwd: str | Path,
    *,
    user_dir: str | os.PathLike[str] | None = None,
) -> AvailableSkill | None:
    """Resolve a skill reference to a skill.

    Accepts ``user:<name>`` / ``project:<name>`` scoped references, or a bare
    skill name. Bare names resolve project-first (project skills take
    precedence over user skills with the same name).
    """
    wanted = skill_name.strip()
    if not wanted:
        return None

    scope: str | None = None
    if ":" in wanted:
        prefix, rest = wanted.split(":", 1)
        if prefix in _SCOPES:
            scope = prefix
            wanted = rest.strip()
    if not wanted or "/" in wanted or "\\" in wanted:
        return None

    candidates = [
        skill for skill in list_available_skills(cwd, user_dir=user_dir)
        if skill.error is None and skill.name == wanted
    ]
    if scope is not None:
        return next((s for s in candidates if s.scope == scope), None)
    for preferred in (PROJECT_SCOPE, USER_SCOPE):
        match = next((s for s in candidates if s.scope == preferred), None)
        if match is not None:
            return match
    return None


# ---------------------------------------------------------------------------
# Catalog rendering (progressive disclosure, tier 1)
# ---------------------------------------------------------------------------

def build_skill_catalog(
    skills: list[AvailableSkill],
    *,
    exclude_paths: set[Path] | None = None,
    max_chars: int = MAX_CATALOG_CHARS,
) -> str:
    """Render the ``<available_skills>`` section for the system prompt.

    Returns an empty string when no skills should be advertised. Project
    skills shadow user skills of the same name. ``exclude_paths`` carries the
    SKILL.md paths already eagerly loaded into the prompt.
    """
    excluded = {p.resolve() for p in (exclude_paths or set())}
    chosen: dict[str, AvailableSkill] = {}
    for skill in sorted(
        (s for s in skills if s.error is None),
        key=lambda s: (0 if s.scope == PROJECT_SCOPE else 1, s.name),
    ):
        if skill.path.resolve() in excluded:
            continue
        chosen.setdefault(skill.name, skill)
    if not chosen:
        return ""

    entries: list[str] = []
    used = 0
    omitted = 0
    for name in sorted(chosen):
        skill = chosen[name]
        description = " ".join(skill.description.split())
        if len(description) > CATALOG_DESCRIPTION_CHARS:
            description = description[:CATALOG_DESCRIPTION_CHARS -
                                      3].rstrip() + "..."
        entry = (
            "  <skill>\n"
            f"    <name>{escape(name)}</name>\n"
            f"    <description>{escape(description)}</description>\n"
            f"    <location>{escape(str(skill.path))}</location>\n"
            "  </skill>"
        )
        if used + len(entry) + 1 > max_chars:
            omitted += 1
            continue
        entries.append(entry)
        used += len(entry) + 1

    if not entries:
        return ""

    omitted_note = (
        f"\n({omitted} additional skill(s) omitted to fit the context budget.)"
        if omitted else ""
    )
    return (
        "# Available skills\n\n"
        "Specialized skills are available for this session. When a task matches "
        "a skill's description, call the `activate_skill` tool with the skill's "
        "name to load its full instructions before proceeding. Skill contents "
        "are not loaded until you activate them. Relative paths inside a skill "
        "resolve against the skill directory shown in `<location>`.\n\n"
        "<available_skills>\n"
        + "\n".join(entries)
        + "\n</available_skills>"
        + omitted_note
    )


# ---------------------------------------------------------------------------
# Activation (progressive disclosure, tiers 2-3)
# ---------------------------------------------------------------------------

def list_skill_resources(base_dir: Path,
                         *,
                         limit: int = MAX_RESOURCE_ENTRIES,
                         max_depth: int = MAX_RESOURCE_DEPTH) -> tuple[list[str], bool]:
    """List bundled files relative to the skill directory (never reads them)."""
    entries: list[str] = []
    truncated = False
    for dirpath, dirnames, filenames in os.walk(base_dir):
        rel_dir = Path(dirpath).relative_to(base_dir)
        depth = len(rel_dir.parts)
        dirnames[:] = sorted(
            d for d in dirnames
            if not d.startswith(".") and d not in {"node_modules", "__pycache__"}
        )
        if depth >= max_depth:
            dirnames[:] = []
        for filename in sorted(filenames):
            if filename.startswith("."):
                continue
            rel = (rel_dir / filename).as_posix() if rel_dir.parts else filename
            if rel == SKILL_FILENAME:
                continue
            if len(entries) >= limit:
                truncated = True
                dirnames[:] = []
                break
            entries.append(rel)
    return entries, truncated


def render_skill_activation(skill: AvailableSkill) -> str:
    """Render the ``<skill_content>`` block returned by ``activate_skill``."""
    raw = skill.path.read_bytes()
    if len(raw) > MAX_SKILL_FILE_BYTES:
        raise SkillError(
            f"{skill.path} exceeds {MAX_SKILL_FILE_BYTES} bytes; refusing to load")
    text = raw.decode("utf-8")
    _frontmatter, body = split_frontmatter(text)
    body = body.strip()
    truncated = False
    if len(body) > MAX_SKILL_BODY_CHARS:
        body = body[:MAX_SKILL_BODY_CHARS]
        truncated = True

    lines = [f'<skill_content name="{escape(skill.name)}">', body, ""]
    lines.append(f"Skill directory: {skill.base_dir}")
    lines.append(
        "Relative paths in the instructions above resolve against the skill directory.")
    resources, truncated_list = list_skill_resources(skill.base_dir)
    if resources:
        lines.append("")
        lines.append("Bundled files (load with your file tools as needed):")
        lines.extend(f"- {entry}" for entry in resources)
        if truncated_list:
            lines.append(
                f"- … (listing truncated at {MAX_RESOURCE_ENTRIES} entries)")
    if truncated:
        lines.append("")
        lines.append(
            f"[Note: skill body truncated to {MAX_SKILL_BODY_CHARS} characters]")
    lines.append("</skill_content>")
    return "\n".join(lines)


class SkillSession:
    """Per-agent skill-activation state shared with the tool layer."""

    def __init__(
        self,
        cwd: str | Path,
        user_dir: str | os.PathLike[str] | None,
        *,
        on_activate: Any = None,
    ) -> None:
        self.cwd = Path(cwd).expanduser().resolve()
        self.user_dir = user_dir
        self._on_activate = on_activate
        self.activated: set[str] = set()

    def clear(self) -> None:
        self.activated.clear()

    def activate(self, name: str) -> str:
        wanted = (name or "").strip()
        if not wanted:
            return "Error: 'name' is required. Pass the skill's name exactly as shown in <available_skills>."
        skill = resolve_available_skill(
            wanted, self.cwd, user_dir=self.user_dir)
        if skill is None:
            available = sorted(
                s.name for s in list_available_skills(self.cwd, user_dir=self.user_dir))
            if available:
                listing = ", ".join(available[:50])
                return (
                    f"Error: unknown skill '{wanted}'. Available skills: {listing}"
                )
            return (
                f"Error: unknown skill '{wanted}'. No skills are available "
                "in this project or user directory."
            )
        if skill.id in self.activated:
            return (
                f"Skill '{skill.id}' is already active in this session; its "
                "instructions are in context. Do not call activate_skill again."
            )
        try:
            content = render_skill_activation(skill)
        except (SkillError, OSError) as exc:
            return f"Error loading skill '{skill.id}': {exc}"
        self.activated.add(skill.id)
        if callable(self._on_activate):
            try:
                self._on_activate(skill.id)
            except Exception:
                pass
        return content


SKILL_SESSION_TOOL = "activate_skill"


def activate_skill_tool_spec(skill_session: SkillSession):
    """Build the ToolSpec for ``activate_skill`` bound to ``skill_session``."""
    from .tools import ToolSpec

    def handler(name: str) -> str:
        return skill_session.activate(name)

    return ToolSpec(
        name=SKILL_SESSION_TOOL,
        description=(
            "Load the full instructions for a skill listed under "
            "<available_skills> in the system prompt. Call this when a task "
            "matches a skill's description, before starting the task. Returns "
            "the skill's instructions plus the location of its directory; "
            "relative paths inside the skill resolve against that directory. "
            "Do not call this for a skill that is already active."
        ),
        parameters={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Exact skill name from <available_skills>.",
                },
            },
            "required": ["name"],
        },
        handler=handler,
    )


def is_skill_content_message(message: dict[str, Any]) -> bool:
    """True for activation outputs (used to exempt them from compaction)."""
    if message.get("role") != "tool":
        return False
    if (message.get("name") or "") == SKILL_SESSION_TOOL:
        return True
    content = message.get("content")
    return isinstance(content, str) and content.lstrip().startswith("<skill_content")


def install_source_roots(user_dir: str | os.PathLike[str] | None = None) -> Path:
    """Return the user skills directory that installs target."""
    base = (
        Path(user_dir).expanduser().resolve()
        if user_dir is not None
        else resolve_user_dir()
    )
    return user_skills_dir(base)
