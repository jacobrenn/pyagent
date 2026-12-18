from __future__ import annotations

import copy
import os
import json
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .compaction import (
    CompactionReport,
    calibrate_estimate,
    estimate_messages_tokens,
    manage_context,
    resolve_limits,
)
from .config import AppConfig, SYSTEM_PROMPT
from .extensions import Ctx, EventBus, NoOpLog
from .mcp_runtime import (
    McpConfigError,
    McpDiscoveryResult,
    McpRunScope,
    get_mcp_manager,
)
from .skills import SkillSession
from .external_tools import (
    DiscoveryResult,
    build_external_tool_specs,
    default_runner_command,
    discover_external_tools,
)
from .llm_client import build_chat_client
from .generation import (
    KNOWN_GENERATION_KEYS,
    ResolvedGeneration,
    backend_for,
    merge_generation,
    normalize_generation,
    resolve_generation,
)
from .model_profiles import ModelProfile, ProfileStore, load_profile_store, save_profile_store, update_profile_store
from .tools import ToolRegistry, create_default_tool_registry
from .run_logging import RunLog, report_warning

TOOL_CALL_NOT_RUN = "Not run: the run ended after an earlier tool call."


class _RunIterator:
    """Own run cleanup even when the underlying generator is never started."""

    def __init__(self, agent: Agent, record: RunLog, user_input: str) -> None:
        self._agent = agent
        self._record = record
        self._generator = agent._run_logged(user_input, record)

    def __iter__(self) -> _RunIterator:
        return self

    def __next__(self) -> dict[str, Any]:
        return next(self._generator)

    def close(self) -> None:
        self._generator.close()
        # An unstarted generator's close() never enters its finally block.
        self._agent._finish_run(self._record)


class Agent:
    def __init__(
        self,
        model: str | None = None,
        profile: str | None = None,
        config: AppConfig | None = None,
        tool_registry: ToolRegistry | None = None,
        project_context: str = "",
        project_context_files: list[str] | None = None,
        external_tool_discovery: DiscoveryResult | None = None,
        allowed_tools: list[str] | tuple[str, ...] | None = None,
        workspace: str | Path | None = None,
        restrict_workspace: bool = False,
        generation: dict[str, Any] | None = None,
        mcp_auth: dict[str, Any] | None = None,
        mcp_scope: McpRunScope | None = None,
        strict_mcp_auth: bool = False,
    ):
        self.config = config or AppConfig.from_env()
        # Generation parameters come from three layered sources (see
        # pyagent/generation.py): the model profile, the agent definition
        # (``generation`` ctor argument), and a per-session override layer set
        # via set_generation(). ``None`` here means "inherit the profile".
        self._definition_generation = normalize_generation(
            generation, source="agent generation")
        self._session_generation: dict[str, Any] = {}
        self.effective_generation: ResolvedGeneration | None = None
        self.generation_warnings: list[str] = []
        self.logging_enabled = self.config.logging_enabled
        self.logging_error: str | None = None
        self.run_id: str | None = None
        self.parent_run_id: str | None = None
        self.last_log_path: Path | None = None
        self.log_saved = False
        self.run_source = "python"
        self.run_metadata: dict[str, Any] = {}
        self._run_log: RunLog | None = None
        self._active_run_generator: _RunIterator | None = None
        self.workspace = Path(workspace or os.getcwd()).expanduser().resolve()
        self.restrict_workspace = restrict_workspace
        self.skill_session = SkillSession(
            self.workspace,
            self.config.user_dir,
            on_activate=self._record_skill_activation,
        )
        self.allowed_tools = frozenset(
            allowed_tools) if allowed_tools is not None else None
        self.profile_store: ProfileStore = load_profile_store(
            self.config.model_profiles_path
        )
        self.active_profile_name = profile or self.config.default_profile or self.profile_store.default_profile
        self.model_override = model.strip() if model else None
        self.external_tool_discovery: DiscoveryResult | None = external_tool_discovery
        self.mcp_discovery: McpDiscoveryResult | None = None
        self._mcp_scope: McpRunScope | None = mcp_scope
        if tool_registry is None:
            self.external_tool_discovery = (
                external_tool_discovery
                if external_tool_discovery is not None
                else self._discover_external_tools()
            )
            self.mcp_discovery = self._discover_mcp_tools(
                mcp_auth, strict_mcp_auth=strict_mcp_auth)
            registry = self._build_tool_registry(
                self._external_specs_from_discovery(
                    self.external_tool_discovery),
                self._mcp_specs_from_discovery(self.mcp_discovery),
            )
        else:
            registry = tool_registry
        self.tool_registry = self._apply_tool_policy(registry)
        self.tools = self.tool_registry.definitions() if self.config.tools_enabled else []
        self.project_context = project_context.strip()
        self.project_context_files = list(project_context_files or [])
        self.prompt_file_created = False
        self.prompt_file_path = None

        # --- Extension event bus. Emits are no-ops until extensions register
        # handlers via load_extensions(). Each logged run binds its own logger. ---
        self._ext_log: Any = NoOpLog()
        self.bus = EventBus(self._ext_log)
        self._session_started = False
        # Ephemeral skill injection. Two buffers keep the lifecycle explicit:
        #   _this_skills  -> injected into the system prompt THIS turn.
        #   _next_skills  -> declared this turn (e.g. at turn_end), applied NEXT
        #                    turn (rotated into _this_skills at the top of run()).
        # ctx.add_skill routes through _add_skill, which targets _this_skills
        # by default but _next_skills during the turn_end emit. This makes a
        # skill declared at turn_start land in the SAME turn's prompt (the
        # system-prompt suffix is re-injected after turn_start fires), while a
        # skill declared at turn_end still applies next turn.
        self._this_skills: set[str] = set()
        self._next_skills: set[str] = set()
        self._skill_target: str = "next"
        self._last_logged_skills: set[str] = set()
        # Base system prompt (without the extension-skill suffix). Set in
        # reset()/run() after before_agent_start so _refresh_system_message can
        # re-append skills each iteration without clobbering base modifications.
        self._system_prompt_base_value: str = ""
        self._ext_ctx = Ctx(self._add_skill, self._ext_log)
        # Context compaction state. Calibration learns the true prompt-token
        # ratio from provider-reported usage; last_compaction feeds /context.
        self._token_calibration = 1.0
        self._last_prompt_tokens: int | None = None
        self._last_usage: dict[str, int] | None = None
        self._last_raw_estimate = 0
        self.last_compaction: CompactionReport | None = None
        self._compaction_client: Any = None

        created, path = self._ensure_system_prompt_file()
        if created:
            self.prompt_file_created = True
            self.prompt_file_path = path

        try:
            self._rebuild_client()
            self.reset()
        except Exception:
            scope = self._mcp_scope
            self._mcp_scope = None
            if scope is not None:
                scope.close()
            raise

    def _discover_external_tools(self) -> DiscoveryResult | None:
        if not self.config.user_tools_enabled:
            return None
        try:
            return discover_external_tools(
                user_dir=self.config.user_dir,
                runner=self.config.tool_runner,
                describe_timeout=self.config.user_tool_describe_timeout,
                extra_tool_dirs=self._extension_tool_dirs(),
            )
        except Exception:
            return None

    def _external_specs_from_discovery(self, discovery: DiscoveryResult | None):
        if discovery is None:
            return None
        return build_external_tool_specs(
            discovery,
            invoke_timeout=self.config.user_tool_timeout,
            runner_command=default_runner_command(discovery.runner),
            cwd=self.workspace,
        )

    def _discover_mcp_tools(
        self,
        mcp_auth: dict[str, Any] | None = None,
        *,
        strict_mcp_auth: bool = False,
    ) -> McpDiscoveryResult | None:
        if not getattr(self.config, "mcp_enabled", True):
            return None
        if self._mcp_scope is not None:
            return self._mcp_scope.discovery
        try:
            scope = get_mcp_manager().open_run_scope(
                mcp_auth or {},
                user_dir=self.config.user_dir,
                connect_timeout=self.config.mcp_connect_timeout,
                strict_required=strict_mcp_auth,
            )
        except McpConfigError:
            # Auth/configuration failures are caller-actionable and must not
            # silently degrade to a tool-less run.
            raise
        except Exception as exc:  # never break agent construction
            return McpDiscoveryResult(
                path="", error=f"MCP discovery failed: {exc}")
        self._mcp_scope = scope
        return scope.discovery

    def _rediscover_mcp_tools(self) -> McpDiscoveryResult | None:
        if not getattr(self.config, "mcp_enabled", True):
            return None
        if self._mcp_scope is not None:
            previous = self._mcp_scope
            try:
                scope = get_mcp_manager().open_run_scope(
                    previous.auth_overrides,
                    user_dir=self.config.user_dir,
                    connect_timeout=self.config.mcp_connect_timeout,
                    strict_required=previous.strict_required,
                )
            except McpConfigError:
                raise
            except Exception as exc:
                return McpDiscoveryResult(
                    path="", error=f"MCP reload failed: {exc}")
            self._mcp_scope = scope
            previous.close()
            return scope.discovery
        try:
            return get_mcp_manager().reload(
                user_dir=self.config.user_dir,
                connect_timeout=self.config.mcp_connect_timeout,
            )
        except Exception as exc:
            return McpDiscoveryResult(
                path="", error=f"MCP reload failed: {exc}")

    def _mcp_specs_from_discovery(self, discovery: McpDiscoveryResult | None):
        if discovery is None:
            return None
        return discovery.specs

    def _build_tool_registry(self, external_specs, mcp_specs):
        return create_default_tool_registry(
            self.config,
            external_specs=external_specs,
            mcp_specs=mcp_specs,
            workspace=self.workspace,
            restrict_workspace=self.restrict_workspace,
            skill_session=self.skill_session,
        )

    def _record_skill_activation(self, name: str) -> None:
        activated = self.run_metadata.setdefault("skills_activated", [])
        if name not in activated:
            activated.append(name)

    def _apply_tool_policy(self, registry: ToolRegistry) -> ToolRegistry:
        if self.allowed_tools is None:
            return registry
        return registry.restricted(self.allowed_tools)

    def reload_external_tools(self) -> DiscoveryResult | None:
        """Re-scan ``~/.pyagent/tools/`` and loaded extensions' tool dirs.

        Tool calling state is preserved (`tools_enabled`, system prompt
        composition); only the registry contents change. The conversation
        is reset so the model sees a clean tool surface.
        """
        discovery = self._rebuild_external_tools()
        self.reset()
        return discovery

    def reload_mcp_tools(self) -> McpDiscoveryResult | None:
        """Reconnect MCP servers, rebuild the registry, reset the conversation.

        Returns the fresh discovery result, or ``None`` when MCP is disabled
        in config. Mirrors :meth:`reload_external_tools`.
        """
        discovery = self._rediscover_mcp_tools()
        self.mcp_discovery = discovery
        registry = self._build_tool_registry(
            self._external_specs_from_discovery(self.external_tool_discovery),
            self._mcp_specs_from_discovery(discovery),
        )
        self.tool_registry = self._apply_tool_policy(registry)
        self.tools = self.tool_registry.definitions() if self.config.tools_enabled else []
        self.reset()
        return discovery

    def _ensure_system_prompt_file(self) -> tuple[bool, str | None]:
        path = self.config.system_prompt_path
        if os.path.exists(path):
            return False, None

        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(SYSTEM_PROMPT)
            return True, path
        except (IOError, OSError) as exc:
            return False, str(exc)

    def _system_prompt_base(self) -> str:
        """Base system prompt: file content + tool-disable notes + project
        context, **excluding** the extension-skill suffix.

        Skills are appended separately by ``_refresh_system_message`` so they
        can be re-injected after ``turn_start`` (where extensions typically
        declare skills for this turn) without rebuilding the whole prompt.
        """
        try:
            with open(self.config.system_prompt_path, "r", encoding="utf-8") as f:
                prompt = f.read().strip()
            if not prompt:
                prompt = SYSTEM_PROMPT
        except (FileNotFoundError, IOError):
            prompt = SYSTEM_PROMPT

        if not self.config.tools_enabled:
            prompt += (
                "\n\nTool calling is disabled for this session. Do not call tools. "
                "Answer using only the conversation and your built-in knowledge."
            )
        elif not self.config.builtin_tools_enabled:
            prompt += (
                "\n\nBuilt-in tools are disabled for this session. "
                "Use only the external tools that are explicitly advertised. "
                "If no tools are available, answer without tools."
            )
        if self.project_context:
            prompt = f"{prompt}\n\n{self.project_context}"
        return prompt

    def _collect_extension_skills(self) -> str:
        """Return the extension-skill suffix for the keys active this turn.

        Logs the injected skill set via the session logger the first time a
        given set is seen (deduped so repeated re-injection within a turn does
        not spam the log). Missing/unreadable skill files are skipped by
        ``collect_skill_text``.
        """
        from .extensions.loader import collect_skill_text

        text = collect_skill_text(self)
        if text and self._this_skills != self._last_logged_skills:
            self._last_logged_skills = set(self._this_skills)
            log_skills = getattr(self._ext_log, "log_extension_skills", None)
            if callable(log_skills):
                log_skills(sorted(self._this_skills), len(text))
        return text

    def _refresh_system_message(self) -> None:
        """Recompose ``messages[0]`` = base prompt + this turn's skill suffix.

        Called after the base is finalized (post ``before_agent_start``) and
        again after every ``turn_start`` so skills declared at ``turn_start``
        reach the LLM in the SAME turn instead of one turn late. Preserves the
        base prompt (including any ``before_agent_start`` modifications); only
        the skill suffix is recomputed. Safe to call each iteration.
        """
        base = self._system_prompt_base_value
        skill_text = self._collect_extension_skills()
        content = f"{base}\n\n{skill_text}" if skill_text else base
        if self.messages and self.messages[0].get("role") == "system":
            self.messages[0]["content"] = content
        else:
            self.messages.insert(0, {"role": "system", "content": content})

    def _add_skill(self, key: str) -> None:
        """``ctx.add_skill`` target: route to this turn or next turn.

        Default target is ``next`` (so mid/late-turn declarations such as
        ``turn_end`` apply next turn, preserving the one-turn-lag contract for
        end-of-turn declarations). The agent sets the target to ``this`` around
        the pre-request emits (``input``, ``before_agent_start``,
        ``turn_start``) so skills declared there land in the current prompt.
        """
        ext = getattr(self._ext_ctx, "extension", "") or ""
        entry = f"{ext}/{key}" if ext else key
        if self._skill_target == "next":
            self._next_skills.add(entry)
        else:
            self._this_skills.add(entry)

    def _rebuild_client(self) -> None:
        existing_client = getattr(self, "client", None)
        if existing_client is not None:
            close = getattr(existing_client, "close", None)
            if callable(close):
                close()
        existing_compaction = getattr(self, "_compaction_client", None)
        if existing_compaction is not None:
            close = getattr(existing_compaction, "close", None)
            if callable(close):
                close()
            self._compaction_client = None

        profile = self.profile_store.get(self.active_profile_name)
        if self.model_override:
            profile = replace(profile, model=self.model_override)
        backend = backend_for(profile.resolved_provider(),
                              profile.resolved_api_mode())
        effective = resolve_generation(
            profile=profile.generation,
            definition=self._definition_generation,
            session=self._session_generation,
            backend=backend,
        )
        self.effective_generation = effective
        self.generation_warnings = list(effective.warnings)
        self.client = build_chat_client(
            profile, timeout=self.config.request_timeout, generation=effective)

    def current_profile(self) -> ModelProfile:
        return self.client.profile

    def profile_names(self) -> list[str]:
        return self.profile_store.names()

    def set_project_context(self, project_context: str, files: list[str] | None = None) -> None:
        self.project_context = project_context.strip()
        self.project_context_files = list(files or [])
        self.reset()

    def set_profile(self, profile: str) -> None:
        self.active_profile_name = profile.strip()
        self.model_override = None
        self._rebuild_client()
        self._emit_model_select(source="profile")

    def reload_profiles(self) -> None:
        current_profile_name = self.active_profile_name
        self.profile_store = load_profile_store(
            self.config.model_profiles_path)
        if current_profile_name not in self.profile_store.profiles:
            self.active_profile_name = self.profile_store.default_profile
            self.model_override = None
        self._rebuild_client()

    def save_profile(self, profile: ModelProfile, make_default: bool = False) -> None:
        update_profile_store(self.profile_store, profile,
                             make_default=make_default)
        save_profile_store(self.profile_store)
        self.profile_store = load_profile_store(self.profile_store.path)

    def set_model(self, model: str) -> None:
        self.model_override = model.strip()
        self._rebuild_client()
        self._emit_model_select(source="override")

    def set_generation(self, deltas: dict[str, Any] | None) -> ResolvedGeneration:
        """Apply per-session generation overrides.

        ``deltas`` may contain ``null`` values to unset a session-set key
        (falling back to the agent-definition/profile layers below).
        """
        layer = normalize_generation(
            deltas, source="session generation", allow_nulls=True)
        merged, _ = merge_generation(
            ("session", self._session_generation), ("session", layer))
        self._session_generation = merged
        self._rebuild_client()
        assert self.effective_generation is not None
        return self.effective_generation

    def clear_generation(self, keys: list[str] | None = None) -> ResolvedGeneration:
        """Clear session generation overrides (all, or the named keys)."""
        if keys is None:
            self._session_generation = {}
        else:
            delta: dict[str, Any] = {}
            for raw_key in keys:
                key = raw_key.strip()
                if key.startswith("extra."):
                    extra_key = key[len("extra."):].strip()
                    if not extra_key:
                        raise ValueError(
                            "Usage: /generation clear extra.<key>")
                    delta.setdefault("extra", {})[extra_key] = None
                    continue
                if key not in KNOWN_GENERATION_KEYS:
                    known = ", ".join(KNOWN_GENERATION_KEYS)
                    raise ValueError(
                        f"Unknown generation key '{key}'. Supported keys: {known}, or extra.<key>.")
                delta[key] = None
            merged, _ = merge_generation(
                ("session", self._session_generation), ("session", delta))
            self._session_generation = merged
        self._rebuild_client()
        assert self.effective_generation is not None
        return self.effective_generation

    def current_generation(self) -> dict[str, Any]:
        """Return the layered generation state for display and APIs."""
        profile = self.profile_store.get(self.active_profile_name)
        effective = self.effective_generation or resolve_generation(
            profile=profile.generation,
            definition=self._definition_generation,
            session=self._session_generation,
            backend=backend_for(profile.resolved_provider(),
                                profile.resolved_api_mode()),
        )
        return {
            "backend": effective.backend,
            "values": dict(effective.values),
            "sources": dict(effective.sources),
            "warnings": list(effective.warnings),
            "layers": {
                "profile": dict(profile.generation),
                "agent": dict(self._definition_generation),
                "session": dict(self._session_generation),
            },
        }

    def set_tools_enabled(self, enabled: bool) -> None:
        self.config.tools_enabled = enabled
        self.tools = self.tool_registry.definitions() if enabled else []
        self.reset()

    def available_models(self) -> tuple[list[str], str | None]:
        response = self.client.list_models()
        if "error" in response:
            return [], str(response["error"])

        names = [name for name in response.get(
            "models", []) if isinstance(name, str) and name]
        return names, None

    def reset(self) -> None:
        self.parent_run_id = None
        session = getattr(self, "skill_session", None)
        if session is not None:
            session.clear()
        self._system_prompt_base_value = self._system_prompt_base()
        self.messages: list[dict[str, Any]] = []
        self._token_calibration = 1.0
        self._last_prompt_tokens = None
        self._last_usage = None
        self._last_raw_estimate = 0
        self.last_compaction = None
        self._refresh_system_message()

    def load_messages(self, messages: list[dict[str, Any]] | None) -> None:
        self.reset()
        if not messages:
            return
        for message in messages:
            if not isinstance(message, dict):
                raise ValueError("messages must contain only objects")
            normalized = self._normalize_message(message)
            if normalized is None:
                continue
            self.messages.append(normalized)

    def _normalize_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        role = message.get("role")
        if not isinstance(role, str) or not role:
            raise ValueError(
                "each message must include a non-empty string role")
        if role == "system":
            return None
        if role not in {"user", "assistant", "tool"}:
            raise ValueError(f"unsupported message role: {role}")

        normalized: dict[str, Any] = {
            "role": role,
            "content": str(message.get("content", "")),
        }

        if role == "assistant":
            tool_calls = message.get("tool_calls")
            if tool_calls is not None:
                if not isinstance(tool_calls, list):
                    raise ValueError("assistant tool_calls must be a list")
                normalized["tool_calls"] = tool_calls
        elif role == "tool":
            tool_call_id = message.get("tool_call_id")
            if tool_call_id is not None:
                normalized["tool_call_id"] = str(tool_call_id)
            name = message.get("name")
            if name is not None:
                normalized["name"] = str(name)
            tool_name = message.get("tool_name")
            if tool_name is not None:
                normalized["tool_name"] = str(tool_name)

        return normalized

    def add_message(self, role: str, content: str, **extra: Any) -> None:
        message = {"role": role, "content": content}
        message.update(extra)
        self._append_run_message(message)

    def _append_run_message(self, message: dict[str, Any]) -> None:
        self.messages.append(message)
        self._record_run_message(message)

    def _record_run_message(self, message: dict[str, Any]) -> None:
        if self._run_log is not None:
            self._run_log.message(message)

    # --- Context compaction ---

    def _get_compaction_client(self) -> Any:
        """Lazily build the client used for summarization.

        Defaults to the active profile's model; ``PYAGENT_COMPACTION_MODEL``
        overrides it with any model reachable through the same profile.
        """
        if self._compaction_client is None:
            profile = self.current_profile()
            model_override = (self.config.compaction_model or "").strip()
            if model_override:
                profile = replace(profile, model=model_override)
            base = self.effective_generation
            backend = base.backend if base is not None else backend_for(
                profile.resolved_provider(), profile.resolved_api_mode())
            values = dict(base.values) if base is not None else {}
            # Summarization is a machine task: default to temperature 0,
            # overridable by any explicitly configured temperature.
            values.setdefault("temperature", 0.0)
            compaction_generation = ResolvedGeneration(
                backend=backend,
                values=values,
                warnings=(),
                sources=dict(base.sources) if base is not None else {},
            )
            self._compaction_client = build_chat_client(
                profile, timeout=self.config.request_timeout,
                generation=compaction_generation)
        return self._compaction_client

    def _compaction_complete(self, system: str, user: str) -> str:
        client = self._get_compaction_client()
        chunks = client.chat_stream(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            tools=None,
        )
        parts: list[str] = []
        for chunk in chunks:
            if "error" in chunk:
                raise RuntimeError(str(chunk["error"]))
            if "usage" in chunk:
                continue
            parts.append(str(chunk.get("content") or ""))
        summary = "".join(parts).strip()
        if not summary:
            raise RuntimeError("compaction model returned an empty summary")
        return summary

    def _record_compaction(self, report: CompactionReport) -> None:
        if self._run_log is not None:
            self._run_log.record("compaction", **report.as_dict())

    def _run_compaction(self, *, force: bool) -> CompactionReport:
        limits = resolve_limits(self.config)
        new_messages, report = manage_context(
            self.messages,
            limits=limits,
            calibration=self._token_calibration,
            complete=self._compaction_complete,
            force=force,
        )
        if report.changed:
            self.messages = new_messages
            self.last_compaction = report
        if report.changed or report.failure:
            self._record_compaction(report)
        return report

    def _manage_context_step(self) -> CompactionReport | None:
        """Compaction for the agent loop; a no-op when disabled or in budget."""
        if not resolve_limits(self.config).enabled:
            return None
        report = self._run_compaction(force=False)
        return report if (report.changed or report.failure) else None

    def compact_now(self) -> CompactionReport:
        """Force a compaction pass (``/compact``), even if disabled by config."""
        return self._run_compaction(force=True)

    def _active_model_name(self) -> str:
        profile = getattr(getattr(self, "client", None), "profile", None)
        model = getattr(profile, "model", None)
        return model or "unknown"

    def context_status(self) -> dict[str, Any]:
        limits = resolve_limits(self.config)
        estimated = estimate_messages_tokens(
            self.messages, self._token_calibration)
        return {
            "enabled": limits.enabled,
            "estimated_tokens": estimated,
            "window": self.config.context_window or None,
            "soft_tokens": limits.soft_tokens,
            "hard_tokens": limits.hard_tokens,
            "keep_recent_tokens": limits.keep_recent_tokens,
            "max_summary_tokens": limits.max_summary_tokens,
            "model": limits.model or self._active_model_name(),
            "calibration": round(self._token_calibration, 2),
            "last_prompt_tokens": self._last_prompt_tokens,
            "last_usage": self._last_usage,
            "last_compaction": (
                self.last_compaction.as_dict() if self.last_compaction else None
            ),
        }

    def _record_usage(self, usage: Any) -> None:
        if not isinstance(usage, dict):
            return
        try:
            prompt = int(usage.get("prompt_tokens") or 0)
        except (TypeError, ValueError):
            return
        normalized: dict[str, int] = {}
        for key in (
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
            "reasoning_tokens",
        ):
            value = usage.get(key)
            if isinstance(value, (int, float)):
                normalized[key] = int(value)
        if prompt > 0:
            self._token_calibration = calibrate_estimate(
                self._token_calibration, prompt, self._last_raw_estimate
            )
            self._last_prompt_tokens = prompt
        self._last_usage = normalized

    # --- Extension event bus plumbing ---

    def attach_logger(self, logger: Any) -> None:
        """Bind (or unbind with ``None``) the SessionLogger used by the bus."""
        log = logger if logger is not None else NoOpLog()
        self._ext_log = log
        self.bus.set_log(log)
        self._ext_ctx.log = log

    def _extension_tool_dirs(self) -> list[Path]:
        """Tool dirs of currently *loaded* package extensions.

        Only loaded extensions contribute, which is what hides an unloaded
        extension's tools from discovery.
        """
        from .extensions.loader import loaded_extension_tool_dirs
        from .user_runtime import resolve_user_dir, user_extensions_dir

        ext_dir = user_extensions_dir(resolve_user_dir(self.config.user_dir))
        return loaded_extension_tool_dirs(ext_dir, self.bus.loaded_extensions())

    def _rebuild_external_tools(self) -> DiscoveryResult | None:
        """Re-scan external tools (user tools + loaded extensions' tools).

        Rebuilds the tool registry in place and refreshes ``self.tools``.
        Does not reset the conversation. Returns the discovery result.
        """
        discovery = self._discover_external_tools()
        self.external_tool_discovery = discovery
        registry = self._build_tool_registry(
            self._external_specs_from_discovery(discovery),
            self._mcp_specs_from_discovery(self.mcp_discovery),
        )
        self.tool_registry = self._apply_tool_policy(registry)
        self.tools = self.tool_registry.definitions() if self.config.tools_enabled else []
        return discovery

    def load_extensions(self, *, start_session: bool = True) -> tuple[list[str], list[tuple[str, str]]]:
        """Load all extensions from ``~/.pyagent/extensions/``.

        Returns ``(loaded, failed)``. Idempotent on reload: handlers from a
        prior load of the same name are cleared first. After loading, the
        external-tool registry is rebuilt so colocated ``tools/`` subdirs of
        loaded extensions become discoverable. Entry points call this after
        constructing the agent.
        """
        from .extensions.loader import load_all
        from .user_runtime import resolve_user_dir, user_extensions_dir

        ext_dir = user_extensions_dir(resolve_user_dir(self.config.user_dir))
        loaded, failed = load_all(self.bus, ext_dir, self._ext_log)
        self._rebuild_external_tools()
        if start_session:
            self.start_session()
        return loaded, failed

    def start_session(self, reason: str = "startup") -> None:
        """Emit ``session_start`` once after extensions load."""
        if self._session_started:
            return
        self._session_started = True
        self.bus.emit("session_start", {"reason": reason}, self._ext_ctx)

    def shutdown_session(self, reason: str = "quit") -> None:
        """Emit ``session_shutdown``."""
        if not self._session_started:
            return
        self._session_started = False
        self.bus.emit("session_shutdown", {"reason": reason}, self._ext_ctx)

    def close(self, reason: str = "shutdown") -> None:
        """Close unfinished generators before releasing their model client."""
        try:
            if self._active_run_generator is not None:
                self._active_run_generator.close()
            # A run ID may have been prepared without creating an iterator.
            if self._run_log is not None:
                self._finish_run(self._run_log)
            self.shutdown_session(reason=reason)
        finally:
            try:
                close = getattr(self.client, "close", None)
                if callable(close):
                    close()
            finally:
                scope = getattr(self, "_mcp_scope", None)
                self._mcp_scope = None
                if scope is not None:
                    scope.close()

    def _emit_model_select(self, source: str) -> None:
        try:
            previous = getattr(self, "_prev_model", None)
            current = self.current_profile().model
        except Exception:
            return
        self.bus.emit(
            "model_select",
            {"model": current, "previous_model": previous, "source": source},
            self._ext_ctx,
        )
        self._prev_model = current

    def _normalize_arguments(self, arguments: Any) -> dict[str, Any]:
        if isinstance(arguments, dict):
            return arguments
        if isinstance(arguments, str):
            try:
                parsed = json.loads(arguments)
                return parsed if isinstance(parsed, dict) else {"value": parsed}
            except json.JSONDecodeError:
                return {}
        return {}

    def _normalize_tool_call(
        self,
        tool_call: dict[str, Any],
        iteration: int,
        index: int,
    ) -> tuple[str, dict[str, Any], str]:
        function = tool_call.get("function", {})
        name = function.get("name", "")
        arguments = self._normalize_arguments(function.get("arguments", {}))
        tool_call_id = tool_call.get("id") or str(
            function.get("index", f"call_{iteration}_{index}")
        )
        return name, arguments, tool_call_id

    def _skip_tool_calls(
        self,
        tool_calls: list[dict[str, Any]],
        iteration: int,
        first_index: int,
    ):
        """Answer tool calls that will not run because the run is ending.

        Every tool call in an assistant message needs a tool message, or the
        saved conversation is rejected by the next model request.
        """
        for index, tool_call in enumerate(tool_calls, start=first_index):
            name, arguments, tool_call_id = self._normalize_tool_call(
                tool_call, iteration, index)
            self._append_run_message(
                {
                    "role": "tool",
                    "name": name or "<invalid>",
                    "content": TOOL_CALL_NOT_RUN,
                    "tool_call_id": tool_call_id,
                }
            )
            if name:
                yield {
                    "type": "tool_call",
                    "tool_call_id": tool_call_id,
                    "name": name,
                    "arguments": arguments,
                }
            yield {
                "type": "tool_result",
                "tool_call_id": tool_call_id,
                "name": name or "<invalid>",
                "result": TOOL_CALL_NOT_RUN,
                "is_error": True,
            }

    def _merge_tool_calls(
        self,
        existing: list[dict[str, Any]],
        incoming: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        merged: dict[str, dict[str, Any]] = {}
        ordered_keys: list[str] = []

        for tool_call in [*existing, *incoming]:
            function = tool_call.get("function", {})
            key = str(
                tool_call.get("id")
                or function.get("index")
                or f"{function.get('name', '')}:{json.dumps(function.get('arguments', {}), sort_keys=True, default=str)}"
            )
            if key not in merged:
                merged[key] = {
                    **tool_call,
                    "function": {
                        **function,
                        "arguments": function.get("arguments", {}),
                    },
                }
                ordered_keys.append(key)
                continue

            current = merged[key]
            current_function = current.setdefault("function", {})
            if function.get("name"):
                current_function["name"] = function["name"]

            incoming_arguments = function.get("arguments", {})
            existing_arguments = current_function.get("arguments", {})
            if isinstance(existing_arguments, dict) and isinstance(incoming_arguments, dict):
                current_function["arguments"] = {
                    **existing_arguments,
                    **incoming_arguments,
                }
            elif isinstance(existing_arguments, str) and isinstance(incoming_arguments, str):
                current_function["arguments"] = existing_arguments + \
                    incoming_arguments
            elif incoming_arguments:
                current_function["arguments"] = incoming_arguments

        return [merged[key] for key in ordered_keys]

    def _format_tool_results_for_fallback(self, tool_results: list[dict[str, Any]]) -> str:
        if not tool_results:
            return ""

        if len(tool_results) == 1:
            result = str(tool_results[0]["result"]).strip()
            return f"\n\n```text\n{result}\n```" if result else ""

        blocks: list[str] = []
        for tool_result in tool_results:
            result = str(tool_result["result"]).strip()
            if not result:
                continue
            blocks.append(
                f"**{tool_result['name']}**\n\n```text\n{result}\n```")
        if not blocks:
            return ""
        return "\n\nHere are the tool results:\n\n" + "\n\n".join(blocks)

    def _should_append_tool_results(self, content: str, tool_results: list[dict[str, Any]]) -> bool:
        if not tool_results:
            return False

        stripped = content.strip()
        if not stripped:
            return True

        return stripped.endswith(":")

    def _logging_warning(self, message: str) -> None:
        self.logging_error = message
        report_warning(message)

    def prepare_run(self, *, source: str | None = None) -> str:
        """Allocate identity/file before a transport publishes the run ID."""
        if self._active_run_generator is not None:
            raise RuntimeError("This agent already has an active run")
        if source is not None:
            self.run_source = source
        if self._run_log is None:
            self.logging_error = None
            self.log_saved = False
            self._run_log = RunLog(self)
            self.run_id = self._run_log.run_id
            logger = self._run_log.logger
            self.last_log_path = logger.path if logger is not None else None
        return self._run_log.run_id

    def run(self, user_input: str) -> _RunIterator:
        """Prepare a run and return its closable iterator without executing it."""
        self.prepare_run()
        record = self._run_log
        assert record is not None
        generator = _RunIterator(self, record, user_input)
        self._active_run_generator = generator
        return generator

    def _finish_run(self, record: RunLog, previous_log: Any = None) -> None:
        """Finalize only the run that owns the active state."""
        if self._run_log is not record:
            return
        try:
            record.finish(self)
            self.log_saved = bool(
                record.started and record.outcome == "completed"
                and record.logger is not None and not record.logger.failed
            )
        finally:
            self._run_log = None
            self._active_run_generator = None
            if record.started:
                self.parent_run_id = record.run_id
            if previous_log is not None:
                self.attach_logger(previous_log)

    def _run_logged(self, user_input: str, record: RunLog):
        previous_log = self._ext_log
        if record.logger is not None:
            self.attach_logger(record.logger)
        generator = self._run(user_input)
        try:
            record.start(self, user_input)
            for event in generator:
                record.event(event)
                yield event
            if record.outcome == "cancelled":
                record.outcome = "failed"
                record.error = "Agent run finished without a final response"
        except Exception as exc:
            record.outcome = "failed"
            record.error = str(exc)
            record.record("error", message=str(exc))
            raise
        finally:
            try:
                generator.close()
            finally:
                self._finish_run(record, previous_log)

    def _run(self, user_input: str):
        ctx = self._ext_ctx

        # Ephemeral skill rotation: skills declared last turn (e.g. at
        # turn_end) become active this turn. _next_skills is cleared for new
        # declarations collected during this turn.
        self._this_skills = set(self._next_skills)
        self._next_skills.clear()

        # input: intercept/transform/handle before the LLM sees it. add_skill
        # during input targets this turn.
        self._skill_target = "this"
        input_event = self.bus.emit(
            "input", {"text": user_input, "source": "user"}, ctx
        )
        self._skill_target = "next"
        action = input_event.get("action", "continue")
        if action == "handled":
            self.add_message("user", input_event.get("text", user_input))
            yield {"type": "assistant_start"}
            self.bus.emit("agent_end", {"messages": list(self.messages)}, ctx)
            yield {"type": "assistant_done", "content": ""}
            return
        if action == "transform" and input_event.get("text") is not None:
            user_input = input_event["text"]

        self.add_message("user", user_input)

        # Rebuild the base prompt from live state every turn (tools/context may
        # have changed since reset()). before_agent_start may rewrite it; its
        # result is stored as the base. Extension skills are appended AFTER
        # turn_start (below), so a skill declared at turn_start lands in this
        # turn's prompt rather than one turn late.
        self._system_prompt_base_value = self._system_prompt_base()
        self._skill_target = "this"
        before = self.bus.emit(
            "before_agent_start",
            {"prompt": user_input, "system_prompt": self._system_prompt_base_value},
            ctx,
        )
        self._skill_target = "next"
        if before.get("system_prompt"):
            self._system_prompt_base_value = before["system_prompt"]
        # Apply rotated skills (from last turn's turn_end) to messages[0].
        self._refresh_system_message()
        self.bus.emit("agent_start", {}, ctx)

        yield {"type": "assistant_start"}
        recent_tool_results: list[dict[str, Any]] = []
        iteration_tool_results: list[dict[str, Any]] = []
        run_thinking_parts: list[str] = []

        try:
            iteration = 0
            while self.config.max_iterations < 0 or iteration < self.config.max_iterations:
                # Compact stored history before building this iteration's
                # request. No-op (and free) when compaction is disabled or
                # history is within budget.
                compaction_report = self._manage_context_step()
                if compaction_report is not None:
                    yield {"type": "compaction", **compaction_report.as_dict()}
                # turn_start: add_skill here targets this turn, then we
                # re-inject the skill suffix so it reaches this iteration's
                # LLM request (fixes the one-turn-late race).
                self._skill_target = "this"
                self.bus.emit(
                    "turn_start",
                    {"turn_index": iteration, "timestamp": datetime.now(
                        timezone.utc).isoformat()},
                    ctx,
                )
                self._skill_target = "next"
                self._refresh_system_message()
                full_response_parts: list[str] = []
                full_tool_calls: list[dict[str, Any]] = []
                iteration_tool_results = []
                yield {
                    "type": "debug",
                    "label": "iteration_start",
                    "data": {"iteration": iteration + 1, "message_count": len(self.messages)},
                }

                # context: prune/redact the request payload (does not mutate
                # stored history). Deepcopy only when an extension cares.
                if self.bus.handlers("context"):
                    context_payload = self.bus.emit(
                        "context", {"messages": copy.deepcopy(
                            self.messages)}, ctx
                    )
                    request_messages = context_payload.get(
                        "messages", self.messages)
                else:
                    request_messages = self.messages

                self._last_raw_estimate = estimate_messages_tokens(
                    request_messages)
                self.bus.emit("message_start", {
                              "message": {"role": "assistant"}}, ctx)
                if self._run_log is not None:
                    self._run_log.record(
                        "model_request", messages=request_messages)
                for chunk in self.client.chat_stream(
                    request_messages,
                    tools=self.tools if self.config.tools_enabled else None,
                ):
                    yield {"type": "debug", "label": "llm_chunk", "data": chunk}
                    if "usage" in chunk:
                        self._record_usage(chunk["usage"])
                        continue
                    if "error" in chunk:
                        error_message = f"API Error: {chunk['error']}"
                        yield {"type": "error", "message": error_message}
                        return

                    thinking = chunk.get("thinking") or ""
                    if thinking:
                        thinking = str(thinking)
                        run_thinking_parts.append(thinking)
                        yield {
                            "type": "thinking_delta",
                            "delta": thinking,
                            "iteration": iteration,
                        }

                    content = chunk.get("content") or ""
                    if content:
                        full_response_parts.append(content)
                        yield {"type": "content_delta", "delta": content}

                    tool_calls = chunk.get("tool_calls") or []
                    if tool_calls:
                        full_tool_calls = self._merge_tool_calls(
                            full_tool_calls, tool_calls)
                        yield {
                            "type": "debug",
                            "label": "merged_tool_calls",
                            "data": full_tool_calls,
                        }

                assistant_message: dict[str, Any] = {
                    "role": "assistant",
                    "content": "".join(full_response_parts),
                }
                if full_tool_calls:
                    assistant_message["tool_calls"] = full_tool_calls
                self.messages.append(assistant_message)

                # message_end: allow replacing the finalized assistant message.
                end_event = self.bus.emit(
                    "message_end", {"message": assistant_message}, ctx)
                replaced = end_event.get("message")
                if isinstance(replaced, dict) and replaced.get("role") == "assistant":
                    assistant_message = replaced
                    self.messages[-1] = assistant_message

                if not full_tool_calls:
                    if self._should_append_tool_results(
                        assistant_message["content"], recent_tool_results
                    ):
                        suffix = self._format_tool_results_for_fallback(
                            recent_tool_results)
                        if suffix:
                            assistant_message["content"] += suffix
                            self.messages[-1]["content"] = assistant_message["content"]
                            yield {
                                "type": "debug",
                                "label": "assistant_tool_result_fallback",
                                "data": {"tool_count": len(recent_tool_results)},
                            }
                            yield {"type": "content_delta", "delta": suffix}
                    self._record_run_message(assistant_message)
                    yield {
                        "type": "debug",
                        "label": "assistant_message_complete",
                        "data": assistant_message,
                    }
                    self.bus.emit(
                        "turn_end",
                        {
                            "turn_index": iteration,
                            "message": assistant_message,
                            "message_count": len(self.messages),
                            "tool_results": list(iteration_tool_results),
                        },
                        ctx,
                    )
                    done_event: dict[str, Any] = {
                        "type": "assistant_done",
                        "content": assistant_message["content"],
                    }
                    if run_thinking_parts:
                        done_event["thinking"] = "".join(run_thinking_parts)
                    yield done_event
                    return

                self._record_run_message(assistant_message)
                end_run = False
                for index, tool_call in enumerate(full_tool_calls):
                    name, arguments, tool_call_id = self._normalize_tool_call(
                        tool_call,
                        iteration,
                        index,
                    )
                    if not name:
                        result = "Error: received malformed tool call from model."
                        self._append_run_message(
                            {
                                "role": "tool",
                                "name": "<invalid>",
                                "content": result,
                                "tool_call_id": tool_call_id,
                            }
                        )
                        recent_tool_results.append(
                            {"name": "<invalid>", "arguments": {}, "result": result}
                        )
                        yield {
                            "type": "tool_result",
                            "tool_call_id": tool_call_id,
                            "name": "<invalid>",
                            "result": result,
                            "is_error": True,
                        }
                        continue

                    yield {
                        "type": "tool_call",
                        "tool_call_id": tool_call_id,
                        "name": name,
                        "arguments": arguments,
                    }

                    # tool_call: audit/gate/mutate before execution.
                    tc_event = self.bus.emit(
                        "tool_call",
                        {"tool_call_id": tool_call_id,
                            "name": name, "input": arguments},
                        ctx,
                    )
                    if tc_event.get("blocked"):
                        reason = tc_event.get(
                            "reason", "Blocked by an extension.")
                        result = f"Blocked: {reason}"
                        self._append_run_message(
                            {
                                "role": "tool",
                                "name": name,
                                "content": result,
                                "tool_call_id": tool_call_id,
                            }
                        )
                        recent_tool_results.append(
                            {"name": name, "arguments": arguments, "result": result}
                        )
                        yield {
                            "type": "tool_result",
                            "tool_call_id": tool_call_id,
                            "name": name,
                            "result": result,
                            "is_error": True,
                        }
                        continue
                    arguments = tc_event.get("input", arguments)

                    result = self.tool_registry.execute(name, arguments)

                    # tool_result: filter/redact/transform the result.
                    is_error = isinstance(
                        result, str) and result.startswith("Error:")
                    tr_event = self.bus.emit(
                        "tool_result",
                        {
                            "tool_call_id": tool_call_id,
                            "name": name,
                            "input": arguments,
                            "content": result,
                            "details": {},
                            "is_error": is_error,
                        },
                        ctx,
                    )
                    result = tr_event.get("content", result)
                    is_error = tr_event.get("is_error", is_error)
                    end_run = bool(tr_event.get("end_run"))

                    # Save an executed tool's result before yielding control;
                    # cancellation must not lose evidence of its side effects.
                    self._append_run_message(
                        {
                            "role": "tool",
                            "name": name,
                            "content": result,
                            "tool_call_id": tool_call_id,
                        }
                    )
                    yield {
                        "type": "debug",
                        "label": "tool_execution",
                        "data": {
                            "name": name,
                            "arguments": arguments,
                            "result_preview": result[:1000],
                        },
                    }
                    recent_tool_results.append(
                        {"name": name, "arguments": arguments, "result": result}
                    )
                    iteration_tool_results.append(
                        {"name": name, "arguments": arguments, "result": result}
                    )
                    yield {
                        "type": "tool_result",
                        "tool_call_id": tool_call_id,
                        "name": name,
                        "result": result,
                        "is_error": bool(is_error),
                    }
                    if end_run:
                        yield from self._skip_tool_calls(
                            full_tool_calls[index + 1:], iteration, index + 1)
                        break

                self.bus.emit(
                    "turn_end",
                    {
                        "turn_index": iteration,
                        "message": assistant_message,
                        "message_count": len(self.messages),
                        "tool_results": list(iteration_tool_results),
                    },
                    ctx,
                )
                if end_run:
                    # tool_result end_run: finish without another model request.
                    done_event = {
                        "type": "assistant_done",
                        "content": assistant_message["content"],
                    }
                    if run_thinking_parts:
                        done_event["thinking"] = "".join(run_thinking_parts)
                    yield done_event
                    return
                iteration += 1

            warning = "Reached maximum iterations without a final answer."
            self._append_run_message({"role": "assistant", "content": warning})
            yield {"type": "content_delta", "delta": f"\n\n{warning}"}
            yield {"type": "assistant_done", "content": warning}
        finally:
            self.bus.emit("agent_end", {"messages": list(self.messages)}, ctx)
