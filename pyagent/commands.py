from __future__ import annotations
import json
from typing import TYPE_CHECKING, Any
from difflib import get_close_matches
from .generation import (
    KNOWN_GENERATION_KEYS,
    GenerationError,
    format_generation,
    normalize_generation,
)
from .model_profiles import (
    ModelProfile,
    default_base_url_for_provider,
    normalize_thinking,
)
from .external_tools import find_tool_script, move_tool_script
from .scaffold import ScaffoldError, create_user_tool
from .tools import BUILTIN_ORIGIN, EXTERNAL_ORIGIN, MCP_ORIGIN
from .project_context import (
    GLOBAL_SCOPE,
    PROJECT_SCOPE,
    load_full_context,
    resolve_available_skill,
)

if TYPE_CHECKING:
    from .ui import PyAgentApp


def _truncate(text: str, max_chars: int = 500) -> str:
    if len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}..."

# --- Helper Parsers ---


def _parse_bool_option(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_max_iterations(value: str) -> tuple[int | None, str | None]:
    try:
        iterations = int(value.strip())
    except ValueError:
        return None, "Max iterations must be an integer. Use `-1` for infinite."
    if iterations == 0 or iterations < -1:
        return None, "Max iterations must be a positive integer or `-1` for infinite."
    return iterations, None


def _parse_profile_add_options(app: PyAgentApp, args: list[str]) -> tuple[dict[str, Any], str | None]:
    if not args:
        return {}, "Usage: `/profile add <name> provider=<provider> model=<model> [api_mode=chat_completions|responses] [thinking=off|auto|low|medium|high] [base_url=<url>] [api_key_env=<ENV>] [api_key=<KEY>] [default=true|false] [switch=true|false] [header.<Name>=<Value>] [generation.<key>=<value> ...]`"
    name = args[0].strip()
    if not name:
        return {}, "Profile name must not be empty."
    options: dict[str, Any] = {"name": name, "headers": {}, "generation": {}}
    for token in args[1:]:
        if "=" not in token:
            return {}, f"Invalid option `{token}`. Expected key=value."
        key, value = token.split("=", 1)
        normalized_key = key.strip().lower()
        value = value.strip()
        if not normalized_key:
            return {}, f"Invalid option `{token}`."
        if normalized_key.startswith("header."):
            header_name = key[len("header."):].strip()
            if not header_name:
                return {}, f"Invalid header option `{token}`."
            options["headers"][header_name] = value
            continue
        if normalized_key.startswith("generation."):
            generation_key = normalized_key[len("generation."):].strip()
            if not generation_key:
                return {}, f"Invalid generation option `{token}`."
            try:
                parsed_value = _coerce_generation_token(generation_key, value)
            except (ValueError, json.JSONDecodeError) as exc:
                return {}, f"Invalid generation option `{token}`: {exc}"
            if generation_key.startswith("extra."):
                extra_key = generation_key[len("extra."):].strip()
                if not extra_key:
                    return {}, f"Invalid generation option `{token}`: `extra.` requires a key."
                options["generation"].setdefault(
                    "extra", {})[extra_key] = parsed_value
            else:
                if generation_key not in KNOWN_GENERATION_KEYS:
                    known = ", ".join(KNOWN_GENERATION_KEYS)
                    return {}, f"Unknown generation key `{generation_key}` in `{token}`. Supported keys: {known}, or extra.<key>."
                options["generation"][generation_key] = parsed_value
            continue
        if normalized_key in {"default", "switch"}:
            options[normalized_key] = _parse_bool_option(value)
            continue
        options[normalized_key] = value
    generation = options.get("generation") or {}
    if generation:
        try:
            options["generation"] = normalize_generation(
                generation, source="profile generation")
        except GenerationError as exc:
            return {}, str(exc)
    options["generation"] = generation
    provider = str(options.get("provider", "")).strip()
    model = str(options.get("model", "")).strip()
    if not provider or not model:
        return {}, "`provider` and `model` are required."
    return options, None


def _coerce_generation_token(key: str, raw: str) -> Any:
    """Coerce a slash-command scalar into the right JSON type for ``key``."""
    if key in {"top_k", "max_tokens", "seed"}:
        try:
            return int(raw, 10)
        except ValueError:
            raise ValueError(
                f"`{key}` must be an integer, got `{raw}`.") from None
    if key in {"temperature", "top_p", "frequency_penalty", "presence_penalty"}:
        try:
            return float(raw)
        except ValueError:
            raise ValueError(
                f"`{key}` must be a number, got `{raw}`.") from None
    if key == "stop":
        text = raw.strip()
        if text.startswith("["):
            value = json.loads(text)  # may raise json.JSONDecodeError
            if not isinstance(value, list):
                raise ValueError("`stop` must be a JSON list of strings.")
            return value
        return [item.strip() for item in text.split(",") if item.strip()]
    if key.startswith("extra."):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    known = ", ".join(KNOWN_GENERATION_KEYS)
    raise ValueError(
        f"Unknown generation key `{key}`. Supported keys: {known}, or extra.<key>.")


def _generation_note(agent: Any) -> str:
    state = agent.current_generation()
    lines = [
        f"Effective generation (backend `{state['backend']}`): `{format_generation(state['values'])}`"]
    warnings = state.get("warnings") or []
    lines.extend(f"Warning: {warning}" for warning in warnings)
    return "\n".join(lines)


# --- Command Handlers ---


def handle_help(app: PyAgentApp, args: list[str]) -> bool:
    app._add_system_note(app._command_help_text())
    return True


def handle_tools(app: PyAgentApp, args: list[str]) -> bool:
    if not args:
        app._add_system_note(app._format_tools_list())
        return True
    action = args[0].lower()
    rest = args[1:]
    if action in {"on", "off"} and not rest:
        enabled = action == "on"
        app.agent.set_tools_enabled(enabled)
        state = "enabled" if enabled else "disabled"
        app._add_system_note(
            f"Tools {state} for this session. Conversation reset so the updated system prompt takes effect.")
        app._set_status(app._ready_status())
        return True
    if action == "reload" and not rest:
        discovery = app.agent.reload_external_tools()
        registry = app.agent.tool_registry
        external_count = len(registry.names_by_origin(EXTERNAL_ORIGIN))
        mcp_count = len(registry.names_by_origin(MCP_ORIGIN))
        details = [
            f"Reloaded external tools from `{app.agent.config.user_dir}/tools/`.",
            f"Built-in tools: `{len(registry.names_by_origin(BUILTIN_ORIGIN))}`",
            f"External tools registered: `{external_count}`",
            f"MCP tools registered: `{mcp_count}`",
        ]
        if discovery is not None:
            if discovery.broken:
                details.append(
                    f"Skipped due to errors: `{len(discovery.broken)}`")
            if discovery.disabled:
                details.append(
                    f"Disabled scripts: `{len(discovery.disabled)}`")
            if not discovery.runner_available and discovery.runner_message:
                details.append(
                    f"Runner unavailable: {discovery.runner_message}")
        app._add_system_note("\n".join(details))
        app._set_status(app._ready_status())
        return True
    if action == "new":
        if len(rest) != 1:
            app._add_system_note("Usage: `/tools new <name>`")
            return True
        try:
            created = create_user_tool(
                rest[0], user_dir=app.agent.config.user_dir)
        except ScaffoldError as exc:
            app._add_system_note(f"Could not create tool: {exc}")
            return True
        app._add_system_note(
            f"Created starter tool at `{created}`.\n\nEdit it, then run `/tools reload` to register it.")
        return True
    if action in {"enable", "disable"}:
        if len(rest) != 1:
            app._add_system_note(f"Usage: `/tools {action} <name>`")
            return True
        new_path, error = move_tool_script(
            rest[0], user_dir=app.agent.config.user_dir, enable=(action == "enable"))
        if error or new_path is None:
            app._add_system_note(error or "Unknown error.")
            return True
        app._add_system_note(
            f"Moved tool to `{new_path}`.\n\nRun `/tools reload` to apply the change.")
        return True
    if action == "open":
        if len(rest) != 1:
            app._add_system_note("Usage: `/tools open <name>`")
            return True
        located = find_tool_script(rest[0], user_dir=app.agent.config.user_dir)
        if located is None:
            app._add_system_note(
                f"No tool named `{rest[0]}` was found under `{app.agent.config.user_dir}/tools/`.")
            return True
        app._add_system_note(f"Tool script path: `{located}`")
        return True
    app._add_system_note(app._tools_usage_text())
    return True


def handle_profiles(app: PyAgentApp, args: list[str]) -> bool:
    if len(args) == 1 and args[0].lower() == "reload":
        try:
            app.agent.reload_profiles()
        except ValueError as exc:
            app._add_system_note(f"Could not reload profiles: `{exc}`")
            return True
        app._add_system_note(
            f"Reloaded profiles from `{app.agent.profile_store.path}`. Active profile: `{app.agent.current_profile().name}`.")
        app._set_status(app._ready_status())
        return True
    current = app.agent.current_profile().name
    lines = []
    default_name = app.agent.profile_store.default_profile
    for name in app.agent.profile_names():
        profile = app.agent.profile_store.get(name)
        markers = []
        if name == current:
            markers.append("current")
        if name == default_name:
            markers.append("default")
        marker_text = f" ({', '.join(markers)})" if markers else ""
        auth = f"api_key_env={profile.api_key_env}" if profile.api_key_env else (
            "inline api key" if profile.api_key else "no api key")
        lines.append(
            f"- `{name}`{marker_text} — `{profile.provider}` • `{profile.resolved_api_mode()}` • `{profile.model}` • `{profile.base_url}` • {auth}")
    app._add_system_note("Saved profiles:\n" + ("\n".join(lines) if lines else "<no profiles>") +
                         f"\n\nProfile file: `{app.agent.profile_store.path}`")
    return True


def handle_profile(app: PyAgentApp, args: list[str]) -> bool:
    if not args:
        profile = app.agent.current_profile()
        lines = [
            "Current profile:",
            f"- Name: `{profile.name}`",
            f"- Provider: `{profile.provider}`",
            f"- API mode: `{profile.resolved_api_mode()}`",
            f"- Thinking: `{profile.thinking}`",
            f"- Model: `{profile.model}`",
            f"- Base URL: `{profile.base_url}`",
            f"- API key env: `{profile.api_key_env or '<none>'}`",
        ]
        if profile.generation:
            lines.append(
                f"- Generation: `{format_generation(profile.generation)}`")
        app._add_system_note("\n".join(lines))
        return True
    if args[0].lower() == "add":
        options, error = _parse_profile_add_options(app, args[1:])
        if error:
            app._add_system_note(error)
            return True
        provider = str(options.get("provider", "")).strip()
        profile_name = str(options.get("name", "")).strip()
        model = str(options.get("model", "")).strip()
        headers = options.get("headers") or {}
        make_default = bool(options.get("default", False))
        switch_to = bool(options.get("switch", False))
        try:
            base_url = str(options.get("base_url")
                           or default_base_url_for_provider(provider)).strip()
            profile = ModelProfile(
                name=profile_name, provider=provider, model=model, base_url=base_url,
                api_mode=str(options.get("api_mode", "chat_completions")),
                thinking=normalize_thinking(options.get("thinking", "off")),
                api_key=str(options.get("api_key", "")).strip() or None,
                api_key_env=str(options.get(
                    "api_key_env", "")).strip() or None,
                headers={str(k): str(v) for k, v in headers.items()},
                generation=dict(options.get("generation") or {}),
            )
            app.agent.save_profile(profile, make_default=make_default)
            if switch_to:
                app.agent.set_profile(profile.name)
        except ValueError as exc:
            app._add_system_note(f"Could not save profile: `{exc}`")
            return True
        details = [f"Saved profile `{profile.name}`.", f"Provider: `{profile.provider}`", f"API mode: `{profile.resolved_api_mode()}`", f"Thinking: `{profile.thinking}`", f"Model: `{profile.model}`",
                   f"Base URL: `{profile.base_url}`", f"Profile file: `{app.agent.profile_store.path}`"]
        if profile.generation:
            details.append(
                f"Generation: `{format_generation(profile.generation)}`")
        if make_default:
            details.append("Set as default profile.")
        if switch_to:
            details.append("Switched to the new profile.")
        app._add_system_note("\n".join(details))
        app._set_status(app._ready_status())
        return True
    profile_name = " ".join(args).strip()
    old_profile = app.agent.current_profile().name
    try:
        app.agent.set_profile(profile_name)
    except ValueError as exc:
        app._add_system_note(str(exc))
        return True
    app._add_system_note(
        f"Switched profile from `{old_profile}` to `{app.agent.current_profile().name}`. Conversation preserved.")
    app._set_status(app._ready_status())
    return True


def handle_model(app: PyAgentApp, args: list[str]) -> bool:
    profile = app.agent.current_profile()
    if not args:
        app._add_system_note(
            f"Current model:\n- Profile: `{profile.name}`\n- Provider: `{profile.provider}`\n- API mode: `{profile.resolved_api_mode()}`\n- Model: `{profile.model}`\nUsage:\n- `/model list` — list models from the current endpoint\n- `/model <name>` — override the active profile's model")
        return True
    if len(args) == 1 and args[0].lower() == "list":
        model_names, error = app.agent.available_models()
        if error:
            app._add_system_note(f"Could not list models: `{error}`")
            return True
        if not model_names:
            app._add_system_note(
                "This endpoint did not report any available models.")
            return True
        app._add_system_note(
            f"Available models for `{profile.name}`:\n" + "\n".join(f"- `{name}`" for name in model_names))
        return True
    new_model = " ".join(args).strip()
    if not new_model:
        app._add_system_note("Usage: `/model list` or `/model <name>`")
        return True
    old_model = profile.model
    if new_model == old_model:
        app._add_system_note(f"Already using model `{new_model}`.")
        return True
    app.agent.set_model(new_model)
    app._add_system_note(
        f"Switched model from `{old_model}` to `{new_model}` within profile `{profile.name}`.")
    app._set_status(app._ready_status())
    return True


def handle_max_iterations(app: PyAgentApp, args: list[str]) -> bool:
    if len(args) != 1:
        app._add_system_note("Usage: `/max_iterations <positive integer|-1>`")
        return True
    max_iterations, error = _parse_max_iterations(args[0])
    if error:
        app._add_system_note(error)
        return True
    app.agent.config.max_iterations = max_iterations
    app._add_system_note(
        f"Set agent tool-loop max iterations to {app._max_iterations_text()} for this session.")
    app._set_status(app._ready_status())
    return True


def handle_generation(app: PyAgentApp, args: list[str]) -> bool:
    agent = app.agent
    usage = (
        "Usage:\n"
        "- `/generation` — show effective generation parameters and their sources\n"
        "- `/generation set <key> <value>` — set a session override (e.g. `/generation set temperature 0.2`)\n"
        "- `/generation set extra.<key> <value>` — provider-specific passthrough (e.g. `/generation set extra.min_p 0.05`)\n"
        "- `/generation unset <key>` — remove a session override (e.g. `/generation unset temperature`)\n"
        "- `/generation clear` — remove all session overrides\n"
        f"Keys: {', '.join(KNOWN_GENERATION_KEYS)}. `max_tokens` -1 = unlimited; unset also means unlimited.\n"
        "Session overrides apply only to this session. Persist via `pyagent profiles update <name> --generation ...` "
        "or the HTTP API."
    )
    if not args:
        state = agent.current_generation()
        layers = state["layers"]
        lines = [f"Generation parameters (backend `{state['backend']}`):"]
        lines.append(f"- Effective: `{format_generation(state['values'])}`")
        for key, label in (("profile", "Profile"), ("agent", "Agent definition"), ("session", "Session override")):
            layer = layers.get(key) or {}
            lines.append(
                f"- {label}: `{format_generation(layer) if layer else '-'}`")
        sources = state.get("sources") or {}
        if sources:
            lines.append(
                "- Source: " + ", ".join(f"`{k}` ← {v}" for k, v in sorted(sources.items())))
        for warning in state.get("warnings") or []:
            lines.append(f"- Warning: {warning}")
        lines.append("")
        lines.append(usage)
        app._add_system_note("\n".join(lines))
        return True

    action = args[0].strip().lower()
    rest = args[1:]

    if action == "set":
        if len(rest) < 2:
            app._add_system_note(usage)
            return True
        key = rest[0].strip()
        raw_value = " ".join(rest[1:]).strip()
        try:
            parsed = _coerce_generation_token(key, raw_value)
            if key.startswith("extra."):
                extra_key = key[len("extra."):].strip()
                if not extra_key:
                    raise ValueError(
                        "`extra.` requires a key, e.g. `extra.min_p`.")
                delta: dict[str, Any] = {"extra": {extra_key: parsed}}
            else:
                if key not in KNOWN_GENERATION_KEYS:
                    known = ", ".join(KNOWN_GENERATION_KEYS)
                    raise ValueError(
                        f"Unknown generation key `{key}`. Supported keys: {known}, or extra.<key>.")
                delta = {key: parsed}
            normalized = normalize_generation(delta, source="generation")
        except (ValueError, json.JSONDecodeError) as exc:
            app._add_system_note(
                f"Could not set generation parameter: `{exc}`")
            return True
        agent.set_generation(normalized)
        app._add_system_note(
            _generation_note(agent) + "\nApplies to this session only.")
        app._set_status(app._ready_status())
        return True

    if action == "unset":
        if len(rest) != 1:
            app._add_system_note("Usage: `/generation unset <key>`")
            return True
        try:
            agent.clear_generation([rest[0]])
        except ValueError as exc:
            app._add_system_note(
                f"Could not unset generation parameter: `{exc}`")
            return True
        app._add_system_note(_generation_note(agent))
        app._set_status(app._ready_status())
        return True

    if action in {"clear", "reset"}:
        agent.clear_generation()
        app._add_system_note(
            "Cleared session generation overrides. " + _generation_note(agent))
        app._set_status(app._ready_status())
        return True

    app._add_system_note(usage)
    return True


def handle_status(app: PyAgentApp, args: list[str]) -> bool:
    profile = app.agent.current_profile()
    app._add_system_note(
        f"Current status:\n- {app._status_summary()}\n- Base URL: `{profile.base_url}`\n- Profile file: `{app.agent.profile_store.path}`\n"
        f"- Agent tool-loop max iterations: {app._max_iterations_text()}\n- Generation: `{format_generation(app.agent.current_generation()['values'])}`\n- Built-in tools enabled: `{app.agent.config.builtin_tools_enabled}`\n"
        f"- User-tools enabled: `{app.agent.config.user_tools_enabled}`\n- Bash enabled: `{app.agent.config.bash_enabled}`\n"
        f"- Bash read-only: `{app.agent.config.bash_readonly_mode}`\n"
        f"- Compaction: `{'on' if app.agent.config.compaction_enabled else 'off'}` (window: `{app.agent.config.context_window or 'auto'}`)\n- Instruction context files loaded: `{len(app.agent.project_context_files)}`\n"
        f"- Working directory: `{app._runtime_workspace()}`"
    )
    return True


def handle_cwd(app: PyAgentApp, args: list[str]) -> bool:
    app._add_system_note(
        f"Current agent workspace: `{app._runtime_workspace()}`")
    return True


def handle_history(app: PyAgentApp, args: list[str]) -> bool:
    if args and args[0].lower() == "search":
        query = " ".join(args[1:]).strip()
        if not query:
            app._add_system_note("Usage: `/history search <text>`")
            return True
        matches = [entry for entry in app.input_history if query.lower()
                   in entry.lower()]
        if not matches:
            app._add_system_note(
                f"No prompt history entries matched `{query}`.")
            return True
        history_lines = "\n".join(
            f"- {_truncate(entry.replace(chr(10), ' ⏎ '), 160)}" for entry in matches[-10:])
        app._add_system_note(
            f"Prompt history matches for `{query}`:\n{history_lines}")
        return True
    if not app.input_history:
        app._add_system_note("Prompt history is empty.")
    else:
        history_lines = "\n".join(
            f"{i + 1}. {_truncate(entry.replace(chr(10), ' ⏎ '), 120)}" for i, entry in enumerate(app.input_history[-10:]))
        app._add_system_note(
            f"Recent prompts:\n{history_lines}\n\nTip: use `/history search <text>` to find an older prompt.")
    return True


def handle_prompt(app: PyAgentApp, args: list[str]) -> bool:
    system_prompt = app.agent.messages[0]["content"] if app.agent.messages else "<missing>"
    app._add_system_note(
        f"Active system prompt:\n\n```text\n{system_prompt}\n```")
    return True


def handle_context(app: PyAgentApp, args: list[str]) -> bool:
    app._add_system_note(app._context_status_text())
    return True


def handle_compact(app: PyAgentApp, args: list[str]) -> bool:
    report = app.agent.compact_now()
    parts: list[str] = []
    if report.pruned_tool_outputs:
        parts.append(f"pruned {report.pruned_tool_outputs} tool output(s)")
    if report.summarized:
        parts.append(
            f"summarized {report.summarized_messages} earlier messages")
    if report.dropped_blocks:
        parts.append(f"dropped {report.dropped_blocks} oldest block(s)")
    if report.failure:
        app._add_system_note(
            f"Compaction incomplete: {report.failure}. "
            f"History is ~{report.estimated_tokens_after:,} tokens."
        )
        return True
    if not parts:
        app._add_system_note(
            f"Nothing to compact — history is within budget (~{report.estimated_tokens_after:,} tokens)."
        )
        return True
    app._add_system_note(
        f"Context compacted: {', '.join(parts)}. "
        f"~{report.estimated_tokens_before:,} → ~{report.estimated_tokens_after:,} tokens."
    )
    return True


def handle_reload_profiles(app: PyAgentApp, args: list[str]) -> bool:
    try:
        app.agent.reload_profiles()
    except ValueError as exc:
        app._add_system_note(f"Could not reload profiles: `{exc}`")
        return True
    app._add_system_note(
        f"Reloaded profiles from `{app.agent.profile_store.path}`. Active profile: `{app.agent.current_profile().name}`.")
    app._set_status(app._ready_status())
    return True


def _reload_context_state(app: PyAgentApp) -> None:
    app.project_context, app.context_sources = load_full_context(
        app.agent.workspace,
        user_dir=app.agent.config.user_dir,
        loaded_user_skills=app.loaded_user_skills,
    )
    app.project_context_files = [
        source.label for source in app.context_sources]
    app.agent.set_project_context(
        app.project_context, app.project_context_files)


def handle_skills(app: PyAgentApp, args: list[str]) -> bool:
    if not args or args[0].lower() == "list":
        from .skills import discover_skills

        discovery = discover_skills(
            app.agent.workspace, user_dir=app.agent.config.user_dir,
            include_invalid=True)
        skills = list(discovery.skills)
        loaded = set(app.loaded_user_skills)
        has_project = any(s.scope == "project" for s in skills)
        lines = [
            f"User skills directory: `{app.agent.config.user_dir}/skills/`",
            "Project skills (`.pyagent/skills/`, `.agents/skills/`, `skills/`): auto-trusted for this workspace — review them before activating",
            f"Loaded into system prompt this session: `{len(loaded)}`",
            "",
            "Available skills:",
        ]
        if not skills:
            lines.append("- _none found_")
        for skill in skills:
            marker = " (loaded)" if skill.id in loaded else ""
            trust = " [project: auto-trusted]" if skill.scope == "project" else ""
            lines.append(f"- `{skill.id}`{trust}{marker}")
            if skill.description:
                lines.append(f"  {skill.description}")
            if skill.error:
                lines.append(f"  error: {skill.error}")
            for diag in skill.diagnostics:
                lines.append(f"  warning: {diag}")
        for diag in discovery.diagnostics:
            lines.append(f"note: {diag}")
        if has_project:
            lines += [
                "",
                "Project skills are auto-trusted (no confirmation prompt) because they "
                "come from the current checkout — review their contents before loading.",
            ]
        lines += [
            "",
            "The model activates skills on demand via the `activate_skill` tool. "
            "`/skills load <id>` eagerly inlines a skill for the whole session.",
        ]
        app._add_system_note("\n".join(lines))
        return True

    action = args[0].lower()
    if action not in {"load", "unload"}:
        app._add_system_note(
            "Usage: `/skills list`, `/skills load <id>`, or `/skills unload <id>`")
        return True
    if len(args) != 2:
        app._add_system_note(f"Usage: `/skills {action} <id-or-path>`")
        return True

    skill_name = args[1]
    skill = resolve_available_skill(
        skill_name,
        app.agent.workspace,
        user_dir=app.agent.config.user_dir,
    )
    if skill is None:
        app._add_system_note(
            f"No skill named `{skill_name}` was found. Use `/skills list` to see available scoped skill IDs."
        )
        return True

    loaded = set(app.loaded_user_skills)
    if action == "load":
        if skill.id in loaded:
            app._add_system_note(
                f"Skill `{skill.id}` is already loaded for this session.")
            return True
        app.loaded_user_skills.append(skill.id)
        previous_files = set(app.agent.project_context_files)
        _reload_context_state(app)
        current_files = set(app.project_context_files)
        added = sorted(current_files - previous_files)
        details = [
            f"Loaded skill `{skill.id}` for this session.", app._context_status_text()]
        if added:
            details.append(
                "Added:\n" + "\n".join(f"- `{path}`" for path in added))
        app._add_system_note("\n\n".join(details))
        app._set_status(app._ready_status())
        return True

    if skill.id not in loaded:
        app._add_system_note(f"Skill `{skill.id}` is not currently loaded.")
        return True
    app.loaded_user_skills = [
        name for name in app.loaded_user_skills if name != skill.id]
    previous_files = set(app.agent.project_context_files)
    _reload_context_state(app)
    current_files = set(app.project_context_files)
    removed = sorted(previous_files - current_files)
    details = [
        f"Unloaded skill `{skill.id}` for this session.", app._context_status_text()]
    if removed:
        details.append(
            "Removed:\n" + "\n".join(f"- `{path}`" for path in removed))
    app._add_system_note("\n\n".join(details))
    app._set_status(app._ready_status())
    return True


def handle_reload_context(app: PyAgentApp, args: list[str]) -> bool:
    previous_files = set(app.agent.project_context_files)
    _reload_context_state(app)
    current_files = set(app.project_context_files)
    added = sorted(current_files - previous_files)
    removed = sorted(previous_files - current_files)
    details = [app._context_status_text()]
    if added:
        details.append("Added:\n" + "\n".join(f"- `{path}`" for path in added))
    if removed:
        details.append(
            "Removed:\n" + "\n".join(f"- `{path}`" for path in removed))
    if not app.project_context_files:
        details = [
            "Reloaded instruction context. No user-global defaults, project AGENTS.md, or explicitly loaded skills were found."]
    app._add_system_note("\n\n".join(details))
    app._set_status(app._ready_status())
    return True


def handle_debug(app: PyAgentApp, args: list[str]) -> bool:
    if not args:
        status = "on" if app.debug_visible else "off"
        app._add_system_note(f"Debug pane is currently `{status}`.")
        return True
    arg = args[0].lower()
    if arg in {"on", "off"}:
        app.debug_visible = arg == "on"
        app._debug_log_widget().display = app.debug_visible
        app._add_system_note(
            f"Debug pane {'enabled' if app.debug_visible else 'disabled'}.")
        return True
    app._add_system_note("Usage: `/debug on` or `/debug off`")
    return True


def _format_mcp_summary(app: "PyAgentApp") -> str:
    from .mcp_config import default_mcp_config_path, load_mcp_config

    agent = app.agent
    config = agent.config
    lines = ["MCP servers:"]
    if not getattr(config, "mcp_enabled", True):
        lines.append("- MCP is disabled (`PYAGENT_MCP_ENABLED=off`).")
        return "\n".join(lines)
    try:
        mcp_config = load_mcp_config()
    except Exception as exc:
        lines.append(f"- Config error: {exc}")
        return "\n".join(lines)
    if not mcp_config.servers:
        lines.append(
            "- _none configured_ — add one with `/mcp add <name> ...` or "
            "`pyagent mcp add` (see `~/.pyagent/mcp.json`)."
        )
        return "\n".join(lines)
    discovery = getattr(agent, "mcp_discovery", None)
    if discovery is not None and discovery.error:
        lines.append(f"- Config error: {discovery.error}")
    status_by_name = {
        s.name: s for s in discovery.servers} if discovery else {}
    registry = agent.tool_registry
    for server in mcp_config.servers:
        status = status_by_name.get(server.name)
        if not server.enabled:
            detail = "disabled"
        elif status is None:
            detail = "not connected"
        elif status.status == "ok":
            detail = f"ok — {status.tool_count} tool(s)"
        else:
            detail = f"error — {status.error or 'unknown error'}"
        target = (
            f"{server.command} {' '.join(server.args)}".strip()
            if server.transport == "stdio"
            else str(server.url)
        )
        lines.append(f"- `{server.name}` — {server.transport} — {detail}")
        lines.append(f"  - `{target}`")
        if status is not None and status.tool_names:
            shown = status.tool_names[:10]
            suffix = "" if len(
                status.tool_names) <= 10 else f" … +{len(status.tool_names) - 10} more"
            lines.append("  - tools: " +
                         ", ".join(f"`{name}`" for name in shown) + suffix)
    mcp_count = len(registry.names_by_origin(MCP_ORIGIN))
    lines.append("")
    lines.append(f"MCP tools registered: `{mcp_count}`")
    lines.append(f"Config: `{default_mcp_config_path()}`")
    return "\n".join(lines)


def handle_mcp(app: PyAgentApp, args: list[str]) -> bool:
    from .mcp_config import (
        McpConfigError,
        remove_server,
        set_server_enabled,
        upsert_server,
    )
    from .mcp_runtime import get_mcp_manager

    agent = app.agent
    config = agent.config
    user_dir = config.user_dir

    def _reload_and_report(action: str) -> str:
        discovery = agent.reload_mcp_tools()
        registry = agent.tool_registry
        mcp_count = len(registry.names_by_origin(MCP_ORIGIN))
        parts = [f"{action}."]
        if discovery is None:
            parts.append("MCP is disabled (`PYAGENT_MCP_ENABLED=off`).")
            return "\n".join(parts)
        parts.append(f"MCP tools registered: `{mcp_count}`")
        if discovery.error:
            parts.append(f"Config error: {discovery.error}")
        _ok, failed, _disabled = discovery.counts()
        if failed:
            parts.append(f"Servers with errors: `{failed}` (see `/mcp`)")
        return "\n".join(parts) + "\nConversation reset so the updated tool surface takes effect."

    if not args:
        app._add_system_note(_format_mcp_summary(app))
        return True

    action = args[0].lower()
    rest = args[1:]

    if action in {"list", "status"}:
        app._add_system_note(_format_mcp_summary(app))
        return True

    if action == "reload":
        if rest:
            app._add_system_note("Usage: `/mcp reload`")
            return True
        app._add_system_note(_reload_and_report("Reloaded MCP servers"))
        app._set_status(app._ready_status())
        return True

    if action in {"enable", "disable"}:
        if len(rest) != 1:
            app._add_system_note(f"Usage: `/mcp {action} <name>`")
            return True
        try:
            updated = set_server_enabled(
                rest[0], action == "enable", user_dir=user_dir)
        except McpConfigError as exc:
            app._add_system_note(f"Could not update MCP config: `{exc}`")
            return True
        if updated is None:
            app._add_system_note(f"No MCP server named `{rest[0]}`.")
            return True
        app._add_system_note(
            _reload_and_report(f"MCP server `{updated.name}` {action}d"))
        app._set_status(app._ready_status())
        return True

    if action == "remove":
        if len(rest) != 1:
            app._add_system_note("Usage: `/mcp remove <name>`")
            return True
        try:
            removed = remove_server(rest[0], user_dir=user_dir)
        except McpConfigError as exc:
            app._add_system_note(f"Could not update MCP config: `{exc}`")
            return True
        if not removed:
            app._add_system_note(f"No MCP server named `{rest[0]}`.")
            return True
        app._add_system_note(_reload_and_report(
            f"Removed MCP server `{rest[0]}`"))
        app._set_status(app._ready_status())
        return True

    if action == "test":
        if len(rest) != 1:
            app._add_system_note("Usage: `/mcp test <name>`")
            return True
        result = get_mcp_manager().test_server(
            rest[0], user_dir=user_dir, timeout=config.mcp_connect_timeout)
        if result.get("ok"):
            tools = result.get("tools", [])
            shown = ", ".join(
                f"`mcp__{result['server']}__{t}`" for t in tools[:20])
            suffix = "" if len(tools) <= 20 else f" … +{len(tools) - 20} more"
            app._add_system_note(
                f"MCP server `{result['server']}` OK — transport `{result.get('transport')}`, "
                f"{result.get('tool_count', 0)} tool(s), handshake {result.get('latency_ms')} ms\n"
                + (f"Tools: {shown}{suffix}" if shown else "No tools exposed.")
            )
        else:
            app._add_system_note(
                f"MCP server `{rest[0]}` FAILED: {result.get('error')}")
        return True

    if action == "add":
        if not rest:
            app._add_system_note(
                "Usage: `/mcp add <name> (command=... [arg=...]... | url=...) [env.KEY=VAL]...`")
            return True
        server = _parse_mcp_add_args(rest)
        if isinstance(server, str):
            app._add_system_note(server)
            return True
        try:
            upsert_server(server, user_dir=user_dir, replace=False)
        except McpConfigError as exc:
            app._add_system_note(f"Could not add MCP server: `{exc}`")
            return True
        app._add_system_note(
            _reload_and_report(f"Added MCP server `{server.name}`")
        )
        app._set_status(app._ready_status())
        return True

    app._add_system_note(
        "Usage: `/mcp` — list servers\n"
        "`/mcp reload` — reconnect and rebuild the tool registry\n"
        "`/mcp add <name> command=<cmd> [arg=...] | url=<url> [header.Name=Value]`\n"
        "`/mcp enable|disable|remove|test <name>`"
    )
    return True


def _parse_mcp_add_args(tokens: list[str]):
    from .mcp_config import validate_server_name, McpConfigError

    name = tokens[0]
    try:
        validate_server_name(name)
    except McpConfigError as exc:
        return str(exc)

    command = None
    url = None
    args: list[str] = []
    env: dict[str, str] = {}
    headers: dict[str, str] = {}
    cwd: str | None = None
    enabled = True
    require_per_run_auth = False

    for token in tokens[1:]:
        if "=" not in token:
            return f"Invalid option `{token}`. Expected key=value."
        key, value = token.split("=", 1)
        key = key.strip()
        if not key:
            return f"Invalid option `{token}`."
        lowered = key.lower()
        if lowered == "command":
            command = value
        elif lowered == "url":
            url = value.strip()
        elif lowered == "arg":
            args.append(value)
        elif lowered == "args":
            args.extend(part for part in value.split(",") if part)
        elif lowered == "cwd":
            cwd = value
        elif lowered in {"disabled", "enabled"}:
            flag = _parse_bool_option(value)
            enabled = flag if lowered == "enabled" else not flag
        elif lowered == "require_per_run_auth":
            require_per_run_auth = _parse_bool_option(value)
        elif key.startswith("env."):
            env[key[len("env."):]] = value
        elif key.lower().startswith("header."):
            headers[key[len("header."):]] = value
        else:
            return f"Unknown option `{key}`."

    if command and url:
        return "Specify either `command=` (stdio) or `url=` (http), not both."
    if not command and not url:
        return "Specify either `command=` (stdio) or `url=` (http)."
    if url and (args or env or cwd):
        return "`arg=`, `env.` and `cwd=` only apply to stdio servers (command=)."

    from .mcp_config import server_from_dict, McpConfigError as _McpConfigError

    payload: dict = {
        "enabled": enabled,
        "require_per_run_auth": require_per_run_auth,
    }
    if command:
        payload["command"] = command.strip()
        payload["args"] = args
        if env:
            payload["env"] = env
        if cwd:
            payload["cwd"] = cwd
    else:
        payload["url"] = (url or "").strip()
        if headers:
            payload["headers"] = headers
    try:
        return server_from_dict(name, payload)
    except _McpConfigError as exc:
        return str(exc)


# --- Registry ---


COMMAND_REGISTRY = {
    "/help": handle_help,
    "/tools": handle_tools,
    "/reload_tools": lambda app, args: handle_tools(app, ["reload"]),
    "/mcp": handle_mcp,
    "/profiles": handle_profiles,
    "/profile": handle_profile,
    "/model": handle_model,
    "/generation": handle_generation,
    "/max_iterations": handle_max_iterations,
    "/status": handle_status,
    "/cwd": handle_cwd,
    "/history": handle_history,
    "/prompt": handle_prompt,
    "/context": handle_context,
    "/compact": handle_compact,
    "/skills": handle_skills,
    "/reload_profiles": handle_reload_profiles,
    "/reload_context": handle_reload_context,
    "/debug": handle_debug,
}
