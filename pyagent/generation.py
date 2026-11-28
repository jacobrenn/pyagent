"""Normalized model generation (sampling) parameters.

PyAgent stores one provider-agnostic ``generation`` object in three places,
merged per key in the following precedence order (highest wins):

1. per-run / per-session overrides (API request field, ``/generation`` TUI
   command, CLI ``--generation`` flag)
2. agent definition (``generation`` field in the agent JSON)
3. model profile (``generation`` field in the profile store)

A layer may set a key to ``null`` to delete it from the layers below; nested
``extra`` objects merge per key the same way. An empty ``extra`` object is
dropped from the result. No key is ever defaulted by PyAgent itself, with two
deliberate exceptions implemented by the backend mappers:

* ``max_tokens`` unset or ``-1`` means *unlimited* output tokens. Ollama
  receives ``num_predict: -1`` explicitly; the OpenAI-compatible backends omit
  the cap entirely.
* the compaction client resolves to ``temperature: 0`` unless a temperature is
  configured explicitly (see ``Agent._get_compaction_client``).

Unknown keys are rejected. Provider-specific knobs that are not part of the
common surface belong in ``extra`` (for example Ollama's ``repeat_penalty``
or vLLM's ``min_p``); ``extra`` is passed through to the request body with
reserved body keys blocked, mirroring the ``httpx_kwargs`` escape hatch for
transport options.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any

# Body keys that ``extra`` may never override.
RESERVED_BODY_KEYS = frozenset({
    "model",
    "messages",
    "input",
    "stream",
    "stream_options",
    "tools",
    "tool_choice",
    "instructions",
    "store",
})

_KEY_ORDER = (
    "temperature",
    "top_p",
    "top_k",
    "max_tokens",
    "seed",
    "frequency_penalty",
    "presence_penalty",
    "stop",
    "extra",
)

_FLOAT_KEYS = {
    "temperature": (0.0, 2.0),
    "top_p": (0.0, 1.0),
    "frequency_penalty": (-2.0, 2.0),
    "presence_penalty": (-2.0, 2.0),
}
_INT_KEYS = {
    "top_k": 0,          # minimum value; 0 disables Top-K on Ollama
    "max_tokens": -1,    # -1 means unlimited
    "seed": None,        # unbounded
}
KNOWN_GENERATION_KEYS = tuple(_KEY_ORDER)


class GenerationError(ValueError):
    """Raised when a generation object fails validation."""


def _is_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _coerce_float(key: str, value: Any) -> float:
    if _is_bool(value) or not isinstance(value, (int, float)):
        raise GenerationError(
            f"generation key '{key}' must be a number, got {value!r}.")
    number = float(value)
    low, high = _FLOAT_KEYS[key]
    if not low <= number <= high:
        raise GenerationError(
            f"generation key '{key}' must be between {low} and {high}, got {number}.")
    return number


def _coerce_int(key: str, value: Any) -> int:
    if _is_bool(value):
        raise GenerationError(
            f"generation key '{key}' must be an integer, got {value!r}.")
    if isinstance(value, float):
        if not value.is_integer():
            raise GenerationError(
                f"generation key '{key}' must be an integer, got {value!r}.")
        value = int(value)
    if not isinstance(value, int):
        raise GenerationError(
            f"generation key '{key}' must be an integer, got {value!r}.")
    minimum = _INT_KEYS[key]
    if minimum is not None and value < minimum:
        hint = " Use -1 for 'unlimited'." if key == "max_tokens" else ""
        raise GenerationError(
            f"generation key '{key}' must be >= {minimum}, got {value}.{hint}")
    return value


def _coerce_stop(value: Any) -> list[str]:
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list):
        raise GenerationError(
            f"generation key 'stop' must be a string or a list of strings, got {value!r}.")
    stops: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item:
            raise GenerationError(
                f"generation key 'stop' entries must be non-empty strings, got {item!r}.")
        stops.append(item)
    if len(stops) > 4:
        raise GenerationError(
            "generation key 'stop' supports at most 4 entries.")
    return stops


def _coerce_extra(value: Any, *, allow_nulls: bool = False) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise GenerationError(
            f"generation key 'extra' must be an object, got {value!r}.")
    extra: dict[str, Any] = {}
    for key, item in value.items():
        if not isinstance(key, str) or not key:
            raise GenerationError(
                "generation 'extra' keys must be non-empty strings.")
        normalized_key = key.strip().lower()
        if normalized_key in RESERVED_BODY_KEYS:
            raise GenerationError(
                f"generation 'extra' key '{key}' is reserved for the request body and cannot be overridden.")
        if normalized_key in KNOWN_GENERATION_KEYS:
            raise GenerationError(
                f"generation 'extra.{key}' duplicates a known generation key; set it directly instead.")
        if item is None and allow_nulls:
            extra[key] = None  # deletion marker in delta layers
            continue
        extra[key] = item
    try:
        json.dumps(extra)
    except (TypeError, ValueError) as exc:
        raise GenerationError(
            f"generation 'extra' must be JSON-serializable: {exc}") from exc
    return extra


def normalize_generation(
    raw: Any,
    *,
    source: str = "generation",
    allow_nulls: bool = False,
) -> dict[str, Any]:
    """Validate and normalize a generation object.

    Raises :class:`GenerationError` on unknown keys, wrong types, or
    out-of-range values. Accepts ``None`` and returns ``{}``.

    With ``allow_nulls=True`` (used for request/override *deltas*), a ``null``
    value marks the key for deletion from lower merge layers instead of being
    treated as a literal value; stored configs must use the default
    ``allow_nulls=False`` so ``null`` can never persist to disk.
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise GenerationError(f"{source} must be a JSON object, got {raw!r}.")
    unknown = sorted(set(raw) - set(KNOWN_GENERATION_KEYS))
    if unknown:
        known = ", ".join(KNOWN_GENERATION_KEYS)
        raise GenerationError(
            f"Unknown {source} key(s): {', '.join(unknown)}. Supported keys: {known}. "
            "Use 'extra' for provider-specific parameters.")

    def _layer_value(key: str, coerce):
        value = raw[key]
        if value is None and allow_nulls:
            return None
        return coerce(key, value)

    normalized: dict[str, Any] = {}
    for key in _FLOAT_KEYS:
        if key in raw:
            normalized[key] = _layer_value(key, _coerce_float)
    for key in _INT_KEYS:
        if key in raw:
            normalized[key] = _layer_value(key, _coerce_int)
    if "stop" in raw:
        normalized["stop"] = _coerce_stop(
            raw["stop"]) if raw["stop"] is not None or not allow_nulls else None
    if "extra" in raw:
        extra = _coerce_extra(raw["extra"], allow_nulls=allow_nulls)
        if extra or allow_nulls:
            normalized["extra"] = extra
    return normalized


def _merge_extra(
    base: dict[str, Any] | None,
    override: dict[str, Any] | None,
    *,
    layer: str,
    sources: dict[str, str],
) -> dict[str, Any]:
    if override is not None and not override:
        return {}  # explicit empty extra clears the whole extra layer
    merged = dict(base or {})
    for key, value in (override or {}).items():
        if value is None:
            merged.pop(key, None)
            sources.pop(f"extra.{key}", None)
        else:
            merged[key] = value
            sources[f"extra.{key}"] = layer
    return merged


def merge_generation(*layers: tuple[str, dict[str, Any] | None]) -> tuple[dict[str, Any], dict[str, str]]:
    """Per-key merge of ``(layer_name, generation)`` layers, lowest precedence first.

    ``None`` values delete a key contributed by lower layers. Returns the
    merged values and a mapping of each resulting key to the name of the layer
    that set it (``extra`` keys are reported as ``extra.<name>``).
    """
    merged: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for layer_name, layer in layers:
        if not layer:
            continue
        for key in KNOWN_GENERATION_KEYS:
            if key not in layer:
                continue
            value = layer[key]
            if key == "extra":
                extra = _merge_extra(merged.get("extra"),
                                     value, layer=layer_name, sources=sources)
                if extra:
                    merged["extra"] = extra
                else:
                    merged.pop("extra", None)
                continue
            if value is None:
                merged.pop(key, None)
                sources.pop(key, None)
            else:
                merged[key] = value
                sources[key] = layer_name
    return merged, sources


_BACKEND_SUPPORT: dict[str, frozenset[str]] = {
    # Native Ollama /api/chat `options` object.
    "ollama": frozenset({"temperature", "top_p", "top_k", "max_tokens", "seed", "stop"}),
    # OpenAI-compatible Chat Completions.
    "chat_completions": frozenset({
        "temperature", "top_p", "max_tokens", "seed",
        "frequency_penalty", "presence_penalty", "stop",
    }),
    # OpenAI Responses API.
    "responses": frozenset({"temperature", "top_p", "max_tokens"}),
}


def backend_for(provider: str, api_mode: str) -> str:
    if provider == "ollama":
        return "ollama"
    return "responses" if api_mode == "responses" else "chat_completions"


@dataclass(frozen=True, slots=True)
class ResolvedGeneration:
    """Generation values ready to be mapped onto a backend request."""

    backend: str
    values: dict[str, Any]
    warnings: tuple[str, ...] = ()
    sources: dict[str, str] = field(default_factory=dict)


def resolve_generation(
    *,
    profile: dict[str, Any] | None = None,
    definition: dict[str, Any] | None = None,
    session: dict[str, Any] | None = None,
    backend: str,
) -> ResolvedGeneration:
    """Merge the profile/agent-definition/session layers and filter to the backend.

    Unsupported keys are dropped with a warning so a strict server never
    receives a parameter it would reject.
    """
    if backend not in _BACKEND_SUPPORT:
        raise GenerationError(f"Unsupported generation backend: {backend!r}.")
    merged, sources = merge_generation(
        ("profile", profile),
        ("agent", definition),
        ("session", session),
    )
    supported = _BACKEND_SUPPORT[backend]
    values: dict[str, Any] = {}
    warnings: list[str] = []
    for key in _KEY_ORDER:
        if key not in merged:
            continue
        if key == "extra" or key in supported:
            values[key] = merged[key]
            continue
        warnings.append(
            f"generation.{key} is not supported by the {backend} backend and will be ignored.")
    kept = set(values) - {"extra"}
    sources = {
        key: layer
        for key, layer in sources.items()
        if key in kept or (key.startswith("extra.") and key[6:] in (values.get("extra") or {}))
    }
    return ResolvedGeneration(
        backend=backend,
        values=values,
        warnings=tuple(warnings),
        sources=sources,
    )


def build_options_payload(resolved: ResolvedGeneration) -> dict[str, Any]:
    """Return the fragments to merge into the backend request body.

    Ollama nests sampling options under ``options`` inside the ``/api/chat``
    body and always receives ``num_predict`` (``-1`` when unlimited) so output
    is never silently truncated. The OpenAI-compatible backends receive
    top-level keys and omit token caps entirely when unlimited.
    """
    values = resolved.values
    extra = dict(values.get("extra") or {})
    max_tokens = values.get("max_tokens")
    unlimited = max_tokens is None or max_tokens == -1

    if resolved.backend == "ollama":
        options: dict[str, Any] = {
            "num_predict": -1 if unlimited else max_tokens}
        for key in ("temperature", "top_p", "top_k", "seed", "stop"):
            if key in values:
                options[key] = values[key]
        options.update(extra)
        return {"options": options}

    payload: dict[str, Any] = {}
    if resolved.backend == "responses":
        for key in ("temperature", "top_p"):
            if key in values:
                payload[key] = values[key]
        if not unlimited:
            payload["max_output_tokens"] = max_tokens
    else:  # chat_completions
        for key in ("temperature", "top_p", "seed", "stop",
                    "frequency_penalty", "presence_penalty"):
            if key in values:
                payload[key] = values[key]
        if not unlimited:
            payload["max_tokens"] = max_tokens
    payload.update(extra)
    return payload


def format_generation(values: dict[str, Any]) -> str:
    """Compact human-readable rendering, used by status and /generation."""
    if not values:
        return "default (unlimited output tokens)"
    parts: list[str] = []
    for key in _KEY_ORDER:
        if key not in values:
            continue
        if key == "max_tokens":
            parts.append(
                "max_tokens=unlimited" if values[key] == -1 else f"max_tokens={values[key]}")
        elif key == "extra":
            parts.append(f"extra={json.dumps(values[key], sort_keys=True)}")
        else:
            parts.append(f"{key}={values[key]}")
    return ", ".join(parts)
