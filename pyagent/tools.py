from __future__ import annotations

from dataclasses import dataclass
import fnmatch
import json
import os
import shutil
import stat
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable

from .config import AppConfig


MAX_TOOL_OUTPUT_CHARS = 12_000

_NOISY_DIR_NAMES = frozenset({"node_modules", "__pycache__", "venv"})


def _is_visible_dir(name: str) -> bool:
    """Directories worth descending into: skip dot-dirs and common noise."""
    return not name.startswith(".") and name not in _NOISY_DIR_NAMES


def _is_visible_file(name: str) -> bool:
    return not name.startswith(".")


def _more_results_marker(limit: int) -> str:
    return (
        f"... [showing first {limit} matches; more not shown - "
        "narrow the query or raise max_results]"
    )


def _atomic_write_text(path: str, content: str) -> None:
    """Write ``content`` to ``path`` atomically, preserving an existing mode."""
    directory = os.path.dirname(path) or "."
    fd, tmp_path = tempfile.mkstemp(
        dir=directory, prefix=".pyagent-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tmp_file:
            tmp_file.write(content)
        try:
            existing_mode = stat.S_IMODE(os.stat(path).st_mode)
            os.chmod(tmp_path, existing_mode)
        except OSError:
            pass
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


BUILTIN_ORIGIN = "builtin"
EXTERNAL_ORIGIN = "external"
MCP_ORIGIN = "mcp"


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., str]

    def definition(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True, slots=True)
class CollisionInfo:
    name: str
    builtin_origin: str
    external_path: str | None
    loser_origin: str = EXTERNAL_ORIGIN


_DROP = object()


def _coerce_number(value: Any, integer: bool):
    if isinstance(value, bool):
        number: float = int(value)
    elif isinstance(value, (int, float)):
        number = value
    elif isinstance(value, str):
        try:
            number = float(value.strip())
        except ValueError:
            return None, False
    else:
        return None, False
    if integer:
        if float(number).is_integer():
            return int(number), True
        return None, False
    return number, True


def _coerce_value(value: Any, schema: Any, *, required: bool, name: str):
    """Coerce ``value`` toward the JSON-schema-ish ``schema``.

    Returns ``(coerced_value, error)``; ``coerced_value`` is _DROP when the
    parameter is optional and explicitly null (caller should omit it).
    Unknown schema types are accepted unchanged (fail open).
    """
    if not isinstance(schema, dict):
        return value, None
    type_field = schema.get("type")
    if type_field is None:
        return value, None
    types = type_field if isinstance(type_field, list) else [type_field]

    if value is None:
        if "null" in types:
            return None, None
        if not required:
            return _DROP, None
        return None, f"{name} must not be null"

    for wanted in types:
        if wanted == "null":
            continue
        if wanted == "string":
            if isinstance(value, str):
                return value, None
            if isinstance(value, (int, float, bool)):
                return str(value), None
            return None, f"{name} must be a string"
        if wanted == "integer":
            coerced, ok = _coerce_number(value, integer=True)
            if ok:
                return coerced, None
        elif wanted == "number":
            coerced, ok = _coerce_number(value, integer=False)
            if ok:
                return coerced, None
        elif wanted == "boolean":
            if isinstance(value, bool):
                return value, None
            if isinstance(value, str):
                lowered = value.strip().lower()
                if lowered in {"true", "1", "yes", "on"}:
                    return True, None
                if lowered in {"false", "0", "no", "off"}:
                    return False, None
            elif isinstance(value, (int, float)) and value in (0, 1):
                return bool(value), None
            return None, f"{name} must be a boolean"
        elif wanted == "array":
            if isinstance(value, list):
                return value, None
            if isinstance(value, str):
                text = value.strip()
                if text.startswith("["):
                    try:
                        parsed = json.loads(text)
                    except ValueError:
                        parsed = None
                    if isinstance(parsed, list):
                        return parsed, None
            return None, f"{name} must be an array"
        elif wanted == "object":
            if isinstance(value, dict):
                return value, None
            if isinstance(value, str):
                text = value.strip()
                if text.startswith("{"):
                    try:
                        parsed = json.loads(text)
                    except ValueError:
                        parsed = None
                    if isinstance(parsed, dict):
                        return parsed, None
            return None, f"{name} must be an object"
        else:
            # Unknown type: accept the value unchanged.
            return value, None
    expected = " or ".join(str(t) for t in types)
    return None, f"{name} must be of type {expected}"


def _validate_tool_arguments(
    parameters: Any,
    arguments: Any,
) -> tuple[dict[str, Any] | None, str | None]:
    """Validate/coerce tool-call arguments against the JSON-schema-ish spec.

    Tolerant by design: unknown properties pass through untouched and unknown
    schema types fail open. Returns ``(coerced_arguments, None)`` on success
    or ``(None, error_message)`` on failure.
    """
    if not isinstance(arguments, dict):
        return None, f"arguments must be a JSON object, got {type(arguments).__name__}"
    if not isinstance(parameters, dict):
        return dict(arguments), None
    properties = parameters.get("properties")
    if not isinstance(properties, dict):
        return dict(arguments), None

    required = parameters.get("required")
    required = set(required) if isinstance(required, list) else set()

    coerced: dict[str, Any] = {}
    errors: list[str] = []
    for name, value in arguments.items():
        schema = properties.get(name)
        if schema is None:
            coerced[name] = value
            continue
        result, error = _coerce_value(
            value, schema, required=name in required, name=name)
        if error:
            errors.append(error)
        elif result is _DROP:
            continue
        else:
            coerced[name] = result

    for name in sorted(required):
        if name not in arguments:
            errors.append(f"missing required parameter '{name}'")

    if errors:
        return None, "; ".join(errors)
    return coerced, None


class ToolRegistry:
    def __init__(
        self,
        builtin_specs: list[ToolSpec],
        external_specs: list[ToolSpec] | None = None,
        mcp_specs: list[ToolSpec] | None = None,
    ):
        self._specs: dict[str, ToolSpec] = {}
        self._origins: dict[str, str] = {}
        self._sources: dict[str, str | None] = {}
        self._collisions: list[CollisionInfo] = []

        for spec in builtin_specs:
            self._add_spec(spec, BUILTIN_ORIGIN)
        for spec in external_specs or []:
            self._add_spec(spec, EXTERNAL_ORIGIN)
        for spec in mcp_specs or []:
            self._add_spec(spec, MCP_ORIGIN)

    @staticmethod
    def _source_of(spec: ToolSpec) -> str | None:
        handler = spec.handler
        source = getattr(handler, "script_path", None)
        if source is None:
            source = getattr(handler, "source_ref", None)
        return str(source) if source is not None else None

    def _add_spec(self, spec: ToolSpec, origin: str) -> None:
        source = self._source_of(spec)
        if spec.name in self._specs:
            self._collisions.append(
                CollisionInfo(
                    name=spec.name,
                    builtin_origin=self._origins[spec.name],
                    external_path=source,
                    loser_origin=origin,
                )
            )
            return
        self._specs[spec.name] = spec
        self._origins[spec.name] = origin
        self._sources[spec.name] = source

    def definitions(self) -> list[dict[str, Any]]:
        return [spec.definition() for spec in self._specs.values()]

    def has(self, name: str) -> bool:
        return name in self._specs

    def names(self) -> list[str]:
        return list(self._specs)

    def origin(self, name: str) -> str | None:
        return self._origins.get(name)

    def source(self, name: str) -> str | None:
        return self._sources.get(name)

    def names_by_origin(self, origin: str) -> list[str]:
        return [name for name, item_origin in self._origins.items() if item_origin == origin]

    def collisions(self) -> list[CollisionInfo]:
        return list(self._collisions)

    def restricted(self, allowed_names: list[str] | tuple[str, ...] | set[str]) -> "ToolRegistry":
        """Return a registry containing only explicitly allowed tool names.

        Entries containing glob characters (``*``, ``?``, ``[``) match by
        ``fnmatch`` — e.g. ``mcp__github__*`` allows every tool from the
        ``github`` MCP server.
        """
        allowed = list(allowed_names)

        def is_allowed(name: str) -> bool:
            for pattern in allowed:
                if pattern == name:
                    return True
                if any(ch in pattern for ch in "*?[") and fnmatch.fnmatchcase(name, pattern):
                    return True
            return False

        restricted = ToolRegistry(builtin_specs=[])
        restricted._specs = {
            name: spec for name, spec in self._specs.items() if is_allowed(name)
        }
        restricted._origins = {
            name: origin for name, origin in self._origins.items() if is_allowed(name)
        }
        restricted._sources = {
            name: source for name, source in self._sources.items() if is_allowed(name)
        }
        restricted._collisions = [
            collision for collision in self._collisions if is_allowed(collision.name)
        ]
        return restricted

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        spec = self._specs.get(name)
        if spec is None:
            return f"Error: tool '{name}' not found."

        coerced, error = _validate_tool_arguments(spec.parameters, arguments)
        if error is not None:
            return f"Error: invalid arguments for tool '{name}': {error}"

        try:
            return spec.handler(**coerced)
        except TypeError as exc:
            return f"Error calling tool '{name}': {exc}"
        except Exception as exc:  # pragma: no cover - defensive fallback
            return f"Unexpected error in tool '{name}': {exc}"


def _truncate(text: str, max_chars: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    """Truncate long text to roughly ``max_chars``, keeping the head and tail.

    Keeping the tail preserves the most actionable part of long command
    output (errors, summaries) while retaining the beginning for context.
    """
    if len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    head_chars = max_chars // 2
    tail_chars = max_chars - head_chars
    return (
        f"{text[:head_chars]}\n\n"
        f"... [truncated {omitted} characters] ...\n\n"
        f"{text[-tail_chars:]}"
    )


def _command_matches_prefix(command: str, prefixes: tuple[str, ...]) -> bool:
    normalized = command.strip().lower()
    for prefix in prefixes:
        candidate = prefix.strip().lower()
        if normalized == candidate or normalized.startswith(f"{candidate} "):
            return True
    return False


def _validate_bash_command(command: str, config: AppConfig) -> str | None:
    stripped = command.strip()
    if not stripped:
        return "Error: empty bash command."

    normalized = f" {stripped.lower()} "
    if any(blocked.lower() in normalized for blocked in config.bash_blocked_substrings):
        return f"Error: command blocked by shell safety policy: {stripped}"

    if config.bash_readonly_mode and not _command_matches_prefix(stripped, config.bash_readonly_prefixes):
        allowed = ", ".join(config.bash_readonly_prefixes)
        return (
            "Error: bash is in read-only mode and this command is not allowed. "
            f"Allowed prefixes: {allowed}"
        )

    return None


def bash(
    command: str,
    timeout: int | None = None,
    config: AppConfig | None = None,
    cwd: str | os.PathLike[str] | None = None,
) -> str:
    """Execute a bash command and return exit code, stdout, and stderr."""
    runtime_config = config or AppConfig.from_env()
    if not runtime_config.bash_enabled:
        return "Error: bash tool is disabled by configuration."

    validation_error = _validate_bash_command(command, runtime_config)
    if validation_error:
        return validation_error

    requested_timeout = timeout
    if requested_timeout is not None:
        try:
            requested_timeout = int(requested_timeout)
        except (TypeError, ValueError):
            return f"Error: timeout must be an integer number of seconds, got {timeout!r}."
        if requested_timeout <= 0:
            return "Error: timeout must be a positive integer number of seconds."

    effective_timeout = (
        requested_timeout if requested_timeout is not None
        else runtime_config.bash_timeout_default
    )
    clamped = False
    max_timeout = runtime_config.bash_timeout_max
    if max_timeout > 0 and effective_timeout > max_timeout:
        effective_timeout = max_timeout
        clamped = True

    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=effective_timeout,
            cwd=str(Path(cwd).expanduser().resolve()
                    ) if cwd is not None else os.getcwd(),
        )
    except subprocess.TimeoutExpired:
        clamp_note = (
            f" (clamped from requested {requested_timeout}s by PYAGENT_BASH_TIMEOUT_MAX)"
            if clamped else ""
        )
        return f"Command timed out after {effective_timeout} seconds{clamp_note}."
    except Exception as exc:
        return f"Error executing bash command: {exc}"

    stdout = _truncate(result.stdout.strip()) or "<empty>"
    stderr = _truncate(result.stderr.strip()) or "<empty>"
    return f"exit_code: {result.returncode}\nstdout:\n{stdout}\nstderr:\n{stderr}"


def list_files(path: str = ".", max_depth: int = 2) -> str:
    """List files and folders beneath a path up to a limited depth.

    Hidden files and noise directories (``node_modules``, ``__pycache__``,
    ``venv``) are skipped. Output is capped at ``MAX_TOOL_OUTPUT_CHARS``;
    when the cap is hit a truncation notice is appended and no more entries
    are walked.
    """
    if not os.path.exists(path):
        return f"Error: path does not exist: {path}"

    base_path = os.path.abspath(path)
    if os.path.isfile(base_path):
        return base_path

    lines: list[str] = [base_path]
    used_chars = len(base_path) + 1
    base_depth = base_path.count(os.sep)
    truncated = False

    def append_line(line: str) -> bool:
        nonlocal used_chars, truncated
        extra = len(line) + 1
        if used_chars + extra > MAX_TOOL_OUTPUT_CHARS:
            truncated = True
            return False
        lines.append(line)
        used_chars += extra
        return True

    stop = False
    for root, dirs, files in os.walk(base_path):
        if stop:
            break
        depth = root.count(os.sep) - base_depth
        dirs[:] = sorted(d for d in dirs if _is_visible_dir(d))

        if depth >= max_depth:
            dirs[:] = []

        for directory in dirs:
            rel = os.path.relpath(os.path.join(
                root, directory), base_path)
            if not append_line(f"{rel}/"):
                stop = True
                break
        if stop:
            break
        for file_name in sorted(f for f in files if _is_visible_file(f)):
            rel = os.path.relpath(os.path.join(root, file_name), base_path)
            if not append_line(rel):
                stop = True
                break

    if truncated:
        lines.append(
            "... [truncated: output limit reached; narrow the path or lower max_depth]")

    return "\n".join(lines)


def _looks_like_glob(query: str) -> bool:
    return any(char in query for char in "*?[]")


def find_files(query: str, path: str = ".", max_results: int = 100) -> str:
    """Find files by substring or glob-style pattern.

    Hidden files and noise directories (``node_modules``, ``__pycache__``,
    ``venv``) are skipped. When more than ``max_results`` matches exist, a
    trailing marker notes that the output was cut off.
    """
    if not os.path.exists(path):
        return f"Error: path does not exist: {path}"

    base_path = os.path.abspath(path)
    query_normalized = query.strip()
    if not query_normalized:
        return "Error: query must not be empty."

    matches: list[str] = []
    use_glob = _looks_like_glob(query_normalized)
    needle = query_normalized.lower()
    overflow = False

    for root, dirs, files in os.walk(base_path):
        dirs[:] = sorted(d for d in dirs if _is_visible_dir(d))
        files = sorted(f for f in files if _is_visible_file(f))
        for file_name in files:
            rel_path = os.path.relpath(
                os.path.join(root, file_name), base_path)
            haystacks = (rel_path.lower(), file_name.lower())
            matched = any(fnmatch.fnmatchcase(value, needle) for value in haystacks) if use_glob else any(
                needle in value for value in haystacks
            )
            if matched:
                matches.append(rel_path)
                if len(matches) > max_results:
                    overflow = True
                    break
        if overflow:
            break

    if overflow:
        return _truncate(
            "\n".join(matches[:max_results]) + "\n" + _more_results_marker(max_results))

    return _truncate("\n".join(matches) if matches else "<no matches>")


def _ripgrep_command(
    ripgrep: str,
    query: str,
    base_path: str,
    glob: str,
    max_results: int,
) -> tuple[list[str], str]:
    """Build the ripgrep argv and the cwd to run it from.

    ``-e`` plus a trailing ``--`` keep queries that start with a dash from
    being parsed as flags. ``--fixed-strings`` and ``--ignore-case`` make the
    ripgrep path match the literal, case-insensitive semantics of the Python
    fallback. ``--max-count`` is per file, so callers must still cap the
    total number of returned lines themselves.
    """
    base_flags = [
        ripgrep,
        "--line-number",
        "--with-filename",
        "--color",
        "never",
        "--sort",
        "path",
        "--fixed-strings",
        "--ignore-case",
        "--max-count",
        str(max_results),
    ]
    if os.path.isfile(base_path):
        # Search the file itself; the glob filter does not apply to an
        # explicitly named file.
        cwd = os.path.dirname(base_path) or os.getcwd()
        return base_flags + ["-e", query, "--", os.path.basename(base_path)], cwd
    return base_flags + ["--glob", glob, "-e", query, "--", "."], base_path


def _search_text_with_ripgrep(
    ripgrep: str,
    query: str,
    base_path: str,
    glob: str,
    max_results: int,
) -> str | None:
    """Search with ripgrep; return ``None`` if ripgrep cannot be used.

    Exit code 0 means matches were found, 1 means no matches, and anything
    higher is an error (e.g. an invalid glob) — in that case the caller falls
    back to the Python implementation rather than silently reporting an
    error or ripgrep's diagnostic output as search results.
    """
    command, cwd = _ripgrep_command(
        ripgrep, query, base_path, glob, max_results)
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, cwd=cwd, timeout=30)
    except Exception:
        return None

    if result.returncode == 0:
        output = result.stdout
    elif result.returncode == 1:
        output = ""
    else:
        return None

    output_lines: list[str] = []
    overflow = False
    for line in output.splitlines():
        parts = line.split(":", 2)
        if len(parts) == 3:
            rel_path = parts[0][2:] if parts[0].startswith(
                "./") else parts[0]
            output_lines.append(f"{rel_path}:{parts[1]}: {parts[2]}")
        else:
            output_lines.append(line)
        # --max-count is per file; enforce the global cap here. Keep one
        # extra line so we can tell the model when results were cut off.
        if len(output_lines) > max_results:
            output_lines.pop()
            overflow = True
            break
    if overflow:
        output_lines.append(_more_results_marker(max_results))
    joined = "\n".join(output_lines).strip()
    return _truncate(joined if joined else "<no matches>")


def _iter_search_files(base_path: str):
    """Yield ``(root, files, single_file)`` honoring hidden-file skipping.

    ``single_file`` is True when ``base_path`` itself is a file (the whole
    file is searched and no glob filter applies). Hidden files and
    directories (dotfiles) are skipped to match ripgrep's default behavior.
    Note the fallback does not apply ``.gitignore`` rules; ripgrep does.
    """
    if os.path.isfile(base_path):
        yield os.path.dirname(base_path), [os.path.basename(base_path)], True
        return
    for root, dirs, files in os.walk(base_path):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        yield root, sorted(f for f in files if not f.startswith(".")), False


def _search_text_fallback(
    base_path: str,
    query: str,
    glob: str,
    max_results: int,
) -> str:
    """Literal, case-insensitive search without ripgrep."""
    matches: list[str] = []
    needle = query.lower()
    overflow = False
    for root, files, single_file in _iter_search_files(base_path):
        for file_name in files:
            absolute_path = os.path.join(root, file_name)
            if single_file:
                rel_path = file_name
            else:
                rel_path = os.path.relpath(absolute_path, base_path)
                if not fnmatch.fnmatchcase(rel_path, glob) and not fnmatch.fnmatchcase(file_name, glob):
                    continue
            try:
                with open(absolute_path, "r", encoding="utf-8") as file:
                    for line_number, line in enumerate(file, start=1):
                        if needle in line.lower():
                            matches.append(
                                f"{rel_path}:{line_number}: {line.rstrip()}")
                            if len(matches) > max_results:
                                overflow = True
                                break
            except (UnicodeDecodeError, OSError):
                continue
            if overflow:
                break
        if overflow:
            break

    if overflow:
        matches = matches[:max_results]
        matches.append(_more_results_marker(max_results))
    return _truncate("\n".join(matches) if matches else "<no matches>")


def search_text(query: str, path: str = ".", glob: str = "*", max_results: int = 50) -> str:
    """Search for text inside files and return matching lines with file paths and line numbers.

    Matching is literal and case-insensitive. At most ``max_results`` matching
    lines are returned (a trailing marker is added when more matches exist).
    Hidden files and directories are skipped. A single-file ``path`` is
    searched directly and the ``glob`` filter does not apply. Uses ripgrep
    when available (honoring ``.gitignore``, sorted by path); otherwise a
    pure-Python fallback with the same literal, case-insensitive semantics
    (without ``.gitignore`` support).
    """
    if not os.path.exists(path):
        return f"Error: path does not exist: {path}"

    if not query.strip():
        return "Error: query must not be empty."

    base_path = os.path.abspath(path)
    ripgrep = shutil.which("rg")
    if ripgrep is not None:
        result = _search_text_with_ripgrep(
            ripgrep, query, base_path, glob, max_results)
        if result is not None:
            return result

    return _search_text_fallback(base_path, query, glob, max_results)


def read_file(path: str, start_line: int = 1, end_line: int | None = None) -> str:
    """Read part or all of a UTF-8 text file.

    Output is capped at ``MAX_TOOL_OUTPUT_CHARS`` characters; when the cap is
    hit the output ends with a truncation marker naming the next
    ``start_line`` to read from. Lines are streamed and the file stops being
    read once ``end_line`` is reached or the output budget is exhausted.
    """
    if not os.path.exists(path):
        return f"Error: file does not exist: {path}"
    if os.path.isdir(path):
        return f"Error: path is a directory, not a file: {path}"

    start_line = max(start_line, 1)
    lines: list[str] = []
    used_chars = 0
    line_number = start_line - 1
    try:
        with open(path, "r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if line_number < start_line:
                    continue
                if end_line is not None and line_number > end_line:
                    break
                entry = f"{line_number}: {line.rstrip()}"
                extra = len(entry) + 1
                if used_chars + extra > MAX_TOOL_OUTPUT_CHARS:
                    lines.append(
                        f"... [truncated at line {line_number}: output limit of "
                        f"{MAX_TOOL_OUTPUT_CHARS} characters reached; "
                        f"continue with start_line={line_number}]"
                    )
                    break
                lines.append(entry)
                used_chars += extra
    except Exception as exc:
        return f"Error reading file {path}: {exc}"

    content = "\n".join(lines)
    return content if content else "<empty>"


def write_file(path: str, content: str) -> str:
    """Write content to a file, creating parent directories if needed."""
    try:
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        _atomic_write_text(path, content)
        return f"Successfully wrote {len(content)} characters to {path}"
    except Exception as exc:
        return f"Error writing to file {path}: {exc}"


def append_file(path: str, content: str) -> str:
    """Append content to a file, creating parent directories if needed."""
    try:
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, "a", encoding="utf-8") as file:
            file.write(content)
        return f"Successfully appended {len(content)} characters to {path}"
    except Exception as exc:
        return f"Error appending to file {path}: {exc}"


def edit_file(
    path: str,
    edits: list[dict[str, str]] | None = None,
    old_text: str | None = None,
    new_text: str | None = None,
) -> str:
    """Replace one or more unique exact text blocks in a file."""
    if not os.path.exists(path):
        return f"Error: file does not exist: {path}"

    try:
        with open(path, "r", encoding="utf-8") as file:
            content = file.read()
    except Exception as exc:
        return f"Error reading {path}: {exc}"

    requested_edits = list(edits or [])
    if old_text is not None:
        if new_text is None:
            return "Error: new_text is required when old_text is provided."
        requested_edits.append({"old_text": old_text, "new_text": new_text})

    if not requested_edits:
        return "Error: no edits were provided."

    replacements: list[tuple[int, int, str]] = []
    for index, requested_edit in enumerate(requested_edits, start=1):
        old = requested_edit.get("old_text")
        replacement = requested_edit.get("new_text")
        if old is None or replacement is None:
            return f"Error: edit #{index} must include old_text and new_text."

        match_count = content.count(old)
        if match_count == 0:
            return f"Error: old_text for edit #{index} not found in {path}"
        if match_count > 1:
            return (
                f"Error: old_text for edit #{index} matched {match_count} locations in {path}. "
                "Please provide a more specific snippet."
            )

        start = content.index(old)
        end = start + len(old)
        replacements.append((start, end, replacement))

    sorted_replacements = sorted(replacements, key=lambda item: item[0])
    for (_, current_end, _), (next_start, _, _) in zip(sorted_replacements, sorted_replacements[1:]):
        if next_start < current_end:
            return f"Error: requested edits overlap in {path}."

    updated = content
    for start, end, replacement in reversed(sorted_replacements):
        updated = f"{updated[:start]}{replacement}{updated[end:]}"

    try:
        _atomic_write_text(path, updated)
    except Exception as exc:
        return f"Error writing {path}: {exc}"

    count = len(requested_edits)
    return f"Successfully edited {path} with {count} replacement{'s' if count != 1 else ''}"


def _resolve_bound_path(
    path: str,
    *,
    workspace: Path | None,
    restrict_workspace: bool,
) -> tuple[str | None, str | None]:
    if workspace is None:
        return path, None
    try:
        candidate = Path(path).expanduser()
        resolved = candidate.resolve() if candidate.is_absolute() else (
            workspace / candidate).resolve()
    except (OSError, RuntimeError) as exc:
        return None, f"Error: could not resolve path {path!r}: {exc}"
    if restrict_workspace and not resolved.is_relative_to(workspace):
        return None, f"Error: path is outside the agent workspace: {path}"
    return str(resolved), None


def _default_builtin_specs(
    config: AppConfig,
    *,
    workspace: str | os.PathLike[str] | None = None,
    restrict_workspace: bool = False,
    skill_session=None,
) -> list[ToolSpec]:
    workspace_path = Path(workspace).expanduser(
    ).resolve() if workspace is not None else None

    def bound(path: str) -> tuple[str | None, str | None]:
        return _resolve_bound_path(
            path,
            workspace=workspace_path,
            restrict_workspace=restrict_workspace,
        )

    def bash_handler(command: str, timeout: int | None = None) -> str:
        return bash(
            command=command,
            timeout=timeout,
            config=config,
            cwd=workspace_path,
        )

    def list_files_handler(path: str = ".", max_depth: int = 2) -> str:
        resolved, error = bound(path)
        return error or list_files(path=resolved or path, max_depth=max_depth)

    def find_files_handler(query: str, path: str = ".", max_results: int = 100) -> str:
        resolved, error = bound(path)
        return error or find_files(query=query, path=resolved or path, max_results=max_results)

    def search_text_handler(
        query: str,
        path: str = ".",
        glob: str = "*",
        max_results: int = 50,
    ) -> str:
        resolved, error = bound(path)
        return error or search_text(
            query=query,
            path=resolved or path,
            glob=glob,
            max_results=max_results,
        )

    def read_file_handler(
        path: str,
        start_line: int = 1,
        end_line: int | None = None,
    ) -> str:
        resolved, error = bound(path)
        return error or read_file(
            path=resolved or path,
            start_line=start_line,
            end_line=end_line,
        )

    def write_file_handler(path: str, content: str) -> str:
        resolved, error = bound(path)
        return error or write_file(path=resolved or path, content=content)

    def append_file_handler(path: str, content: str) -> str:
        resolved, error = bound(path)
        return error or append_file(path=resolved or path, content=content)

    def edit_file_handler(
        path: str,
        edits: list[dict[str, str]] | None = None,
        old_text: str | None = None,
        new_text: str | None = None,
    ) -> str:
        resolved, error = bound(path)
        return error or edit_file(
            path=resolved or path,
            edits=edits,
            old_text=old_text,
            new_text=new_text,
        )

    specs = [
        ToolSpec(
            name="bash",
            description=(
                "Execute a bash command in the current working directory. This tool may be restricted "
                "by safety policy or read-only mode. Output is truncated in the middle when very long; "
                "the timeout is capped by PYAGENT_BASH_TIMEOUT_MAX (default 600 seconds)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The bash command to run."},
                    "timeout": {
                        "type": ["integer", "null"],
                        "description": "Optional timeout in seconds.",
                        "default": config.bash_timeout_default,
                    },
                },
                "required": ["command"],
            },
            handler=bash_handler,
        ),
        ToolSpec(
            name="list_files",
            description=(
                "List files and folders under a path up to a limited depth. "
                "Hidden and noise directories (node_modules, __pycache__, venv) are skipped; "
                "a truncation notice is appended if the output limit is reached."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "The path to inspect.", "default": "."},
                    "max_depth": {
                        "type": "integer",
                        "description": "Maximum directory depth to descend.",
                        "default": 2,
                    },
                },
            },
            handler=list_files_handler,
        ),
        ToolSpec(
            name="find_files",
            description=(
                "Find files by substring or glob-style pattern. Hidden files and noise "
                "directories are skipped; when results are capped, a trailing marker notes that "
                "more matches exist."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Substring or glob-style filename query."},
                    "path": {"type": "string", "description": "Base path to search.", "default": "."},
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of matching paths to return.",
                        "default": 100,
                    },
                },
                "required": ["query"],
            },
            handler=find_files_handler,
        ),
        ToolSpec(
            name="search_text",
            description=(
                "Search for text inside files (literal, case-insensitive) and return matching "
                "lines with paths and line numbers. At most max_results lines are returned. "
                "Hidden files and directories are skipped."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Literal text to search for."},
                    "path": {"type": "string", "description": "Base path to search.", "default": "."},
                    "glob": {
                        "type": "string",
                        "description": "Optional glob filter for filenames.",
                        "default": "*",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of matching lines to return.",
                        "default": 50,
                    },
                },
                "required": ["query"],
            },
            handler=search_text_handler,
        ),
        ToolSpec(
            name="read_file",
            description=(
                "Read the contents of a text file, optionally limited by line range. "
                "Output is capped; when truncated, the output states the line to continue from."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "The path to the file."},
                    "start_line": {
                        "type": "integer",
                        "description": "The first 1-based line number to read.",
                        "default": 1,
                    },
                    "end_line": {
                        "type": ["integer", "null"],
                        "description": "Optional last line number (inclusive-style slice endpoint).",
                        "default": None,
                    },
                },
                "required": ["path"],
            },
            handler=read_file_handler,
        ),
        ToolSpec(
            name="write_file",
            description="Write content to a file, overwriting it if it already exists.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "The path to the file."},
                    "content": {"type": "string", "description": "The content to write."},
                },
                "required": ["path", "content"],
            },
            handler=write_file_handler,
        ),
        ToolSpec(
            name="append_file",
            description="Append content to the end of a file, creating it if needed.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "The path to the file."},
                    "content": {"type": "string", "description": "The content to append."},
                },
                "required": ["path", "content"],
            },
            handler=append_file_handler,
        ),
        ToolSpec(
            name="edit_file",
            description=(
                "Replace one or more unique exact text blocks in a file. Prefer the edits array for multiple "
                "replacements; old_text/new_text is also supported for compatibility."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "The path to the file."},
                    "edits": {
                        "type": "array",
                        "description": "List of exact text replacements to apply.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "old_text": {
                                    "type": "string",
                                    "description": "The exact existing text to replace. It must be unique.",
                                },
                                "new_text": {
                                    "type": "string",
                                    "description": "The replacement text.",
                                },
                            },
                            "required": ["old_text", "new_text"],
                        },
                    },
                    "old_text": {
                        "type": "string",
                        "description": "Single exact existing text block to replace.",
                    },
                    "new_text": {
                        "type": "string",
                        "description": "Replacement text for old_text.",
                    },
                },
                "required": ["path"],
            },
            handler=edit_file_handler,
        ),
    ]
    if skill_session is not None:
        from .skills import activate_skill_tool_spec

        specs.append(activate_skill_tool_spec(skill_session))
    return specs


def create_default_tool_registry(
    config: AppConfig | None = None,
    external_specs: list[ToolSpec] | None = None,
    *,
    mcp_specs: list[ToolSpec] | None = None,
    workspace: str | os.PathLike[str] | None = None,
    restrict_workspace: bool = False,
    skill_session=None,
) -> ToolRegistry:
    runtime_config = config or AppConfig.from_env()
    builtin_specs = (
        _default_builtin_specs(
            runtime_config,
            workspace=workspace,
            restrict_workspace=restrict_workspace,
            skill_session=skill_session,
        )
        if runtime_config.builtin_tools_enabled
        else []
    )
    return ToolRegistry(
        builtin_specs=builtin_specs,
        external_specs=external_specs,
        mcp_specs=mcp_specs,
    )


DEFAULT_TOOL_REGISTRY = create_default_tool_registry()

AVAILABLE_TOOLS = {
    name: spec.handler for name, spec in DEFAULT_TOOL_REGISTRY._specs.items()
}


def get_tool_definitions(registry: ToolRegistry | None = None) -> list[dict[str, Any]]:
    return (registry or DEFAULT_TOOL_REGISTRY).definitions()
