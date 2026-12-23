from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path

from .user_runtime import (
    DEFAULT_TOOL_RUNNER,
    DEFAULT_USER_DIR,
    TOOL_RUNNER_ENV_VAR,
    USER_DIR_ENV_VAR,
    resolve_user_dir,
)


def _parse_csv_env(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _default_profiles_path() -> str:
    return str(Path.home() / ".pyagent" / "profiles.json")


def _default_user_dir() -> str:
    return str(resolve_user_dir())


def _default_system_prompt_path() -> str:
    return str(Path.home() / ".pyagent" / "system_prompt.txt")


SYSTEM_PROMPT = """You are PyAgent, a capable assistant operating in a tool-use loop. You have access to a wide variety of tools to help you answer user queries.

Prefer the tools that will get the job done, explain your reasoning briefly, and use tools when needed. Be precise when making code changes.

After you receive a tool result, continue the task and provide a complete user-facing answer; make sure that you fully answer user requests. If a tool directly answers the question, summarize the result and include the relevant output.
"""


@dataclass(slots=True)
class AppConfig:
    request_timeout: int = 300
    max_iterations: int = 10
    compaction_enabled: bool = False
    context_window: int = 0
    compaction_soft_tokens: int = 0
    compaction_hard_tokens: int = 0
    compaction_keep_recent_tokens: int = 0
    compaction_max_summary_tokens: int = 1024
    compaction_model: str = ""
    stream_batch_interval: float = 0.05
    default_profile: str | None = None
    model_profiles_path: str = _default_profiles_path()
    system_prompt_path: str = _default_system_prompt_path()
    tools_enabled: bool = True
    builtin_tools_enabled: bool = True
    bash_enabled: bool = True
    bash_readonly_mode: bool = False
    bash_timeout_default: int = 60
    bash_timeout_max: int = 600
    bash_blocked_substrings: tuple[str, ...] = (
        "sudo ",
        "rm -",
        "shutdown",
        "reboot",
        "mkfs",
        " dd ",
        "dd if=",
    )
    bash_readonly_prefixes: tuple[str, ...] = (
        "pwd",
        "ls",
        "find",
        "rg",
        "grep",
        "git status",
        "git diff",
        "git log",
        "head",
        "tail",
        "wc",
        "which",
    )
    user_dir: str = DEFAULT_USER_DIR
    user_tools_enabled: bool = True
    user_tool_timeout: float = 60.0
    user_tool_describe_timeout: float = 10.0
    tool_runner: str = DEFAULT_TOOL_RUNNER
    mcp_enabled: bool = True
    mcp_connect_timeout: float = 15.0
    mcp_call_timeout: float = 60.0
    logging_enabled: bool = False
    session_api_enabled: bool = False

    @classmethod
    def from_env(cls) -> "AppConfig":
        defaults = cls()
        # Comma-separated env overrides replace the default list wholesale.
        # When the variable is unset, keep the dataclass default verbatim:
        # round-tripping it through the CSV parser would strip the
        # significant leading/trailing spaces in fragments such as " dd ".
        blocked_substrings_env = os.getenv("PYAGENT_BASH_BLOCKED_SUBSTRINGS")
        readonly_prefixes_env = os.getenv("PYAGENT_BASH_READONLY_PREFIXES")
        return cls(
            session_api_enabled=os.getenv(
                "PYAGENT_SESSION_API", "off").strip().lower()
            in {"1", "true", "yes", "on"},
            logging_enabled=os.getenv("PYAGENT_LOGGING", "off").strip().lower()
            in {"1", "true", "yes", "on"},
            request_timeout=int(
                os.getenv("PYAGENT_REQUEST_TIMEOUT",
                          str(defaults.request_timeout))
            ),
            max_iterations=int(
                os.getenv("PYAGENT_MAX_ITERATIONS",
                          str(defaults.max_iterations))
            ),
            compaction_enabled=os.getenv(
                "PYAGENT_COMPACTION", "off").strip().lower()
            in {"1", "true", "yes", "on"},
            context_window=int(
                os.getenv(
                    "PYAGENT_CONTEXT_WINDOW",
                    str(defaults.context_window),
                )
            ),
            compaction_soft_tokens=int(
                os.getenv(
                    "PYAGENT_COMPACTION_SOFT_TOKENS",
                    str(defaults.compaction_soft_tokens),
                )
            ),
            compaction_hard_tokens=int(
                os.getenv(
                    "PYAGENT_COMPACTION_HARD_TOKENS",
                    str(defaults.compaction_hard_tokens),
                )
            ),
            compaction_keep_recent_tokens=int(
                os.getenv(
                    "PYAGENT_COMPACTION_KEEP_RECENT_TOKENS",
                    str(defaults.compaction_keep_recent_tokens),
                )
            ),
            compaction_max_summary_tokens=int(
                os.getenv(
                    "PYAGENT_COMPACTION_MAX_SUMMARY_TOKENS",
                    str(defaults.compaction_max_summary_tokens),
                )
            ),
            compaction_model=os.getenv(
                "PYAGENT_COMPACTION_MODEL",
                defaults.compaction_model,
            ).strip(),
            stream_batch_interval=float(
                os.getenv(
                    "PYAGENT_STREAM_BATCH_INTERVAL",
                    str(defaults.stream_batch_interval),
                )
            ),
            default_profile=os.getenv("PYAGENT_PROFILE") or None,
            model_profiles_path=os.getenv(
                "PYAGENT_MODEL_PROFILES_PATH",
                defaults.model_profiles_path,
            ),
            system_prompt_path=os.getenv(
                "PYAGENT_SYSTEM_PROMPT_PATH",
                defaults.system_prompt_path,
            ),
            tools_enabled=os.getenv("PYAGENT_TOOLS_ENABLED", str(
                defaults.tools_enabled)).lower()
            in {"1", "true", "yes", "on"},
            builtin_tools_enabled=os.getenv(
                "PYAGENT_BUILTIN_TOOLS_ENABLED",
                str(defaults.builtin_tools_enabled),
            ).lower()
            in {"1", "true", "yes", "on"},
            bash_enabled=os.getenv("PYAGENT_BASH_ENABLED", str(
                defaults.bash_enabled)).lower()
            in {"1", "true", "yes", "on"},
            bash_readonly_mode=os.getenv(
                "PYAGENT_BASH_READONLY_MODE", str(defaults.bash_readonly_mode)
            ).lower()
            in {"1", "true", "yes", "on"},
            bash_timeout_default=int(
                os.getenv(
                    "PYAGENT_BASH_TIMEOUT_DEFAULT",
                    str(defaults.bash_timeout_default),
                )
            ),
            bash_timeout_max=int(
                os.getenv(
                    "PYAGENT_BASH_TIMEOUT_MAX",
                    str(defaults.bash_timeout_max),
                )
            ),
            bash_blocked_substrings=(
                _parse_csv_env(blocked_substrings_env)
                if blocked_substrings_env is not None
                else defaults.bash_blocked_substrings
            ),
            bash_readonly_prefixes=(
                _parse_csv_env(readonly_prefixes_env)
                if readonly_prefixes_env is not None
                else defaults.bash_readonly_prefixes
            ),
            user_dir=os.getenv(USER_DIR_ENV_VAR, defaults.user_dir),
            user_tools_enabled=os.getenv(
                "PYAGENT_USER_TOOLS_ENABLED",
                str(defaults.user_tools_enabled),
            ).lower()
            in {"1", "true", "yes", "on"},
            user_tool_timeout=float(
                os.getenv(
                    "PYAGENT_USER_TOOL_TIMEOUT",
                    str(defaults.user_tool_timeout),
                )
            ),
            user_tool_describe_timeout=float(
                os.getenv(
                    "PYAGENT_USER_TOOL_DESCRIBE_TIMEOUT",
                    str(defaults.user_tool_describe_timeout),
                )
            ),
            tool_runner=os.getenv(TOOL_RUNNER_ENV_VAR, defaults.tool_runner),
            mcp_enabled=os.getenv(
                "PYAGENT_MCP_ENABLED", str(defaults.mcp_enabled)
            ).strip().lower()
            in {"1", "true", "yes", "on"},
            mcp_connect_timeout=float(
                os.getenv(
                    "PYAGENT_MCP_CONNECT_TIMEOUT",
                    str(defaults.mcp_connect_timeout),
                )
            ),
            mcp_call_timeout=float(
                os.getenv(
                    "PYAGENT_MCP_CALL_TIMEOUT",
                    str(defaults.mcp_call_timeout),
                )
            ),
        )
