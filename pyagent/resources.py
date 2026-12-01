from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from urllib import error as urlerror
from urllib import parse, request

from .skills import SKILL_FILENAME, SKILL_NAME_RE, parse_skill_document
from .user_runtime import (
    ensure_user_subdir,
    resolve_user_dir,
    user_skills_dir,
    user_system_prompts_dir,
    user_tools_dir,
)


URL_SCHEMES = {"http", "https"}


@dataclass(frozen=True, slots=True)
class ManagedResource:
    """A user-managed prompt, skill, or tool file under ~/.pyagent."""

    path: Path
    label: str


@dataclass(frozen=True, slots=True)
class ResourceInstallResult:
    source: str
    destination: Path
    bytes_written: int


@dataclass(frozen=True, slots=True)
class ResourceKind:
    name: str
    directory_name: str
    default_suffix: str
    allowed_suffixes: tuple[str, ...]
    include_patterns: tuple[str, ...]
    excluded_dirs: tuple[str, ...] = ()


SKILL_KIND = ResourceKind(
    name="skill",
    directory_name="skills",
    default_suffix=".md",
    # Skills are directories containing a SKILL.md (Agent Skills format).
    allowed_suffixes=(".md",),
    include_patterns=("SKILL.md",),
)

TOOL_KIND = ResourceKind(
    name="tool",
    directory_name="tools",
    default_suffix=".py",
    allowed_suffixes=(".py",),
    include_patterns=("*.py",),
    excluded_dirs=(".cache", "__pycache__"),
)

PROMPT_KIND = ResourceKind(
    name="prompt",
    directory_name="system_prompts",
    default_suffix=".txt",
    allowed_suffixes=(".txt", ".md"),
    include_patterns=("*.txt", "*.md"),
)


def kind_for_name(name: str) -> ResourceKind:
    normalized = name.strip().lower()
    if normalized in {"skill", "skills"}:
        return SKILL_KIND
    if normalized in {"tool", "tools"}:
        return TOOL_KIND
    if normalized in {"prompt", "prompts"}:
        return PROMPT_KIND
    raise ValueError(f"Unknown resource kind: {name}")


def resource_dir(kind: ResourceKind, user_dir: str | os.PathLike[str] | None = None) -> Path:
    base = resolve_user_dir(user_dir)
    if kind is SKILL_KIND:
        return user_skills_dir(base)
    if kind is TOOL_KIND:
        return user_tools_dir(base)
    if kind is PROMPT_KIND:
        return user_system_prompts_dir(base)
    return base / kind.directory_name


def _is_url(source: str) -> bool:
    return parse.urlparse(source).scheme.lower() in URL_SCHEMES


def _safe_filename(name: str) -> str:
    candidate = Path(parse.unquote(name)).name.strip()
    candidate = candidate.replace("\x00", "")
    if candidate in {"", ".", ".."}:
        return ""
    return candidate


def _filename_from_url(source: str) -> str:
    parsed = parse.urlparse(source)
    name = _safe_filename(parsed.path.rstrip("/").rsplit("/", 1)[-1])
    if name:
        return name
    host = parsed.netloc.split(":", 1)[0] or "download"
    return _safe_filename(host) or "download"


def _destination_name(source: str, kind: ResourceKind, explicit_name: str | None) -> str:
    name = explicit_name.strip() if explicit_name else ""
    if name:
        candidate = _safe_filename(name)
    elif _is_url(source):
        candidate = _filename_from_url(source)
    else:
        candidate = _safe_filename(Path(source).expanduser().name)

    if not candidate:
        raise ValueError(
            "Could not determine a destination filename. Use --name.")

    suffix = Path(candidate).suffix
    if not suffix:
        candidate = f"{candidate}{kind.default_suffix}"
    return candidate


def _validate_destination_name(name: str, kind: ResourceKind) -> None:
    path = Path(name)
    if path.name != name or name in {"", ".", ".."}:
        raise ValueError(
            "Destination name must be a single filename, not a path. Apparently directories need boundaries too.")
    if path.suffix.lower() not in kind.allowed_suffixes:
        allowed = ", ".join(kind.allowed_suffixes)
        raise ValueError(
            f"{kind.name.title()} files must use one of: {allowed}")


def _read_source(source: str, *, timeout: float = 30.0) -> bytes:
    if _is_url(source):
        req = request.Request(source, headers={"User-Agent": "pyagent"})
        try:
            with request.urlopen(req, timeout=timeout) as response:
                return response.read()
        except urlerror.URLError as exc:
            raise ValueError(f"Could not download {source}: {exc}") from exc

    path = Path(source).expanduser()
    if not path.is_file():
        raise ValueError(f"Source file does not exist: {path}")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise ValueError(f"Could not read source file {path}: {exc}") from exc


def list_resources(kind: ResourceKind, *, user_dir: str | os.PathLike[str] | None = None) -> list[ManagedResource]:
    root = resource_dir(kind, user_dir)
    if not root.is_dir():
        return []

    seen: set[Path] = set()
    resources: list[ManagedResource] = []
    excluded = set(kind.excluded_dirs)
    for pattern in kind.include_patterns:
        for path in sorted(root.rglob(pattern)):
            if not path.is_file():
                continue
            try:
                relative = path.relative_to(root)
            except ValueError:
                continue
            if any(part in excluded for part in relative.parts[:-1]):
                continue
            resolved = path.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            resources.append(ManagedResource(
                path=resolved, label=relative.as_posix()))
    resources.sort(key=lambda item: item.label)
    return resources


def _write_resource_bytes(
    kind: ResourceKind,
    source: str,
    data: bytes,
    *,
    user_dir: str | os.PathLike[str] | None = None,
    name: str | None = None,
    force: bool = False,
) -> ResourceInstallResult:
    destination_name = _destination_name(source, kind, name)
    _validate_destination_name(destination_name, kind)
    root = ensure_user_subdir(resource_dir(kind, user_dir))
    destination = root / destination_name

    if destination.exists() and not force:
        raise ValueError(
            f"Destination already exists: {destination}. Use --force to overwrite.")

    try:
        tmp = destination.with_name(f".{destination.name}.tmp")
        tmp.write_bytes(data)
        shutil.move(str(tmp), str(destination))
    except OSError as exc:
        raise ValueError(f"Could not write {destination}: {exc}") from exc

    if kind is TOOL_KIND:
        try:
            destination.chmod(destination.stat().st_mode | 0o111)
        except OSError:
            pass

    return ResourceInstallResult(source=source, destination=destination, bytes_written=len(data))


def install_resource(
    kind: ResourceKind,
    source: str,
    *,
    user_dir: str | os.PathLike[str] | None = None,
    name: str | None = None,
    force: bool = False,
) -> ResourceInstallResult:
    if not source.strip():
        raise ValueError("Source must not be empty.")

    data = _read_source(source)
    return _write_resource_bytes(
        kind,
        source,
        data,
        user_dir=user_dir,
        name=name,
        force=force,
    )


def install_resource_bytes(
    kind: ResourceKind,
    data: bytes,
    *,
    source_name: str,
    user_dir: str | os.PathLike[str] | None = None,
    name: str | None = None,
    force: bool = False,
) -> ResourceInstallResult:
    if not source_name.strip() and not (name or "").strip():
        raise ValueError(
            "Could not determine a destination filename. Use name.")
    source = source_name.strip() or str(name or "")
    return _write_resource_bytes(
        kind,
        source,
        data,
        user_dir=user_dir,
        name=name,
        force=force,
    )


def _candidate_remove_names(kind: ResourceKind, target: str) -> list[str]:
    cleaned = target.strip().strip("/")
    if not cleaned:
        return []
    normalized = Path(cleaned).as_posix()
    names = [normalized]
    if kind is SKILL_KIND:
        names.append(f"{normalized}/{SKILL_FILENAME}")
        return names
    if Path(normalized).suffix == "":
        names.extend(
            f"{normalized}{suffix}" for suffix in kind.allowed_suffixes)
    return names


def resolve_resource(kind: ResourceKind, target: str, *, user_dir: str | os.PathLike[str] | None = None) -> ManagedResource | None:
    candidates = set(_candidate_remove_names(kind, target))
    if not candidates:
        return None
    for resource in list_resources(kind, user_dir=user_dir):
        if resource.label in candidates:
            return resource
        if kind is SKILL_KIND:
            # Allow removing a skill by directory name ("name" -> "name/SKILL.md").
            if resource.label == f"{target.strip().strip('/')}/{SKILL_FILENAME}":
                return resource
            continue
        if Path(resource.label).name in candidates:
            return resource
    return None


def remove_resource(kind: ResourceKind, target: str, *, user_dir: str | os.PathLike[str] | None = None) -> Path:
    resource = resolve_resource(kind, target, user_dir=user_dir)
    if resource is None:
        root = resource_dir(kind, user_dir)
        raise ValueError(
            f"No {kind.name} named {target!r} was found under {root}.")
    root = Path(resource_dir(kind, user_dir)).resolve()
    if (
        kind is SKILL_KIND
        and resource.path.name == SKILL_FILENAME
        and resource.path.parent.parent == root
    ):
        try:
            shutil.rmtree(resource.path.parent)
        except OSError as exc:
            raise ValueError(
                f"Could not remove skill directory {resource.path.parent}: {exc}") from exc
        return resource.path.parent
    try:
        resource.path.unlink()
    except OSError as exc:
        raise ValueError(f"Could not remove {resource.path}: {exc}") from exc
    return resource.path


# ── Skills (Agent Skills format) ─────────────────────────────────────────

_MAX_SKILL_FILES = 2000
_MAX_SKILL_FILE_BYTES = 10 * 1024 * 1024
_MAX_SKILL_TOTAL_BYTES = 50 * 1024 * 1024
_SKILL_DIR_IGNORE = {".git", ".hg", ".svn",
                     "node_modules", "__pycache__", ".venv", "venv"}


def _parse_skill_bytes(data: bytes, *, origin: str) -> dict:
    from .skills import SKILL_NAME_RE, SkillError, parse_skill_document

    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"{origin}: skill must be UTF-8 encoded: {exc}") from exc
    try:
        fields, _body = parse_skill_document(text, origin=origin)
    except SkillError as exc:
        raise ValueError(str(exc)) from exc
    name = fields["name"]
    if not SKILL_NAME_RE.match(name):
        raise ValueError(
            f"{origin}: skill name {name!r} is not valid; use lowercase letters, "
            "digits and single hyphens (e.g. 'pdf-processing')")
    return fields


def install_skill_source(
    source: str,
    *,
    user_dir: str | os.PathLike[str] | None = None,
    force: bool = False,
    name: str | None = None,
) -> ResourceInstallResult:
    """Install a skill from a directory, local file, or URL.

    Skills are directories containing a ``SKILL.md`` with YAML frontmatter
    (the Agent Skills format). Installing a single file is only supported
    when that file is itself a valid ``SKILL.md`` (it will be installed as
    ``skills/<name>/SKILL.md``).
    """
    from .skills import SKILL_FILENAME

    src = str(source).strip()
    if not src:
        raise ValueError("Source must not be empty.")
    root = ensure_user_subdir(resource_dir(SKILL_KIND, user_dir))

    def _check_dest(skill_name: str) -> Path:
        if name is not None and name != skill_name:
            raise ValueError(
                f"Requested name {name!r} does not match the skill's "
                f"frontmatter name {skill_name!r}; the install directory is "
                "named after the skill.")
        if not SKILL_NAME_RE.match(skill_name):
            raise ValueError(
                f"Skill name {skill_name!r} is not valid; use lowercase letters, "
                "digits and single hyphens (e.g. 'pdf-processing')")
        dest = root / skill_name
        if dest.exists():
            if not force:
                raise ValueError(
                    f"Destination already exists: {dest}. Use force/--force to overwrite.")
            shutil.rmtree(dest)
        return dest

    def _write(dest: Path, files: dict[str, bytes], src_desc: str) -> ResourceInstallResult:
        total = 0
        for rel, data in files.items():
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            total += len(data)
        return ResourceInstallResult(
            source=src_desc, destination=dest, bytes_written=total)

    def _read_skill_files(base: Path) -> dict[str, bytes]:
        files: dict[str, bytes] = {}
        total = 0
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [
                d for d in dirnames
                if d not in _SKILL_DIR_IGNORE and not d.startswith(".")
            ]
            for filename in sorted(filenames):
                if filename.startswith("."):
                    continue
                full = Path(dirpath) / filename
                rel = full.relative_to(base).as_posix()
                try:
                    size = full.stat().st_size
                except OSError as exc:
                    raise ValueError(f"Could not read {full}: {exc}") from exc
                if size > _MAX_SKILL_FILE_BYTES:
                    raise ValueError(
                        f"{rel}: files larger than {_MAX_SKILL_FILE_BYTES} bytes are not supported")
                total += size
                if len(files) >= _MAX_SKILL_FILES:
                    raise ValueError(
                        f"Skill directory has more than {_MAX_SKILL_FILES} files")
                if total > _MAX_SKILL_TOTAL_BYTES:
                    raise ValueError(
                        f"Skill exceeds the {_MAX_SKILL_TOTAL_BYTES // (1024 * 1024)} MB install limit")
                files[rel] = full.read_bytes()
        return files

    if _is_url(src):
        data = _read_source(src)
        fields = _parse_skill_bytes(data, origin=src)
        dest = _check_dest(fields["name"])
        return _write(dest, {SKILL_FILENAME: data}, src)

    path = Path(src).expanduser()
    if not path.exists():
        raise ValueError(f"Source does not exist: {path}")
    if path.is_dir():
        skill_md = path / SKILL_FILENAME
        if not skill_md.is_file():
            raise ValueError(
                f"{path} is not a skill: missing {SKILL_FILENAME}. "
                "Skills are directories containing a SKILL.md file "
                "(see https://agentskills.io).")
        data = skill_md.read_bytes()
        fields = _parse_skill_bytes(data, origin=str(skill_md))
        dest = _check_dest(fields["name"])
        files = _read_skill_files(path)
        return _write(dest, files, str(path))

    # Single file: only valid if it is itself a SKILL.md document.
    data = path.read_bytes()
    fields = _parse_skill_bytes(data, origin=str(path))
    dest = _check_dest(fields["name"])
    return _write(dest, {SKILL_FILENAME: data}, str(path))
