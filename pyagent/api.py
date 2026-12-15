from __future__ import annotations

import copy
from dataclasses import dataclass
import os
from pathlib import Path
import secrets
import shutil
import tempfile
import threading
from typing import Any
from urllib import parse
from uuid import UUID

from .config import AppConfig
from .generation import (
    GenerationError,
    merge_generation,
    normalize_generation,
)
from .run_logging import prepare_run_id
from .extension_resources import (
    install_extension_bytes,
    install_extension_url,
    normalize_extension_name,
)
from .external_tools import find_tool_script, move_tool_script
from .mcp_config import (
    McpConfigError,
    default_mcp_config_path,
    load_mcp_config,
    preserve_redacted_values,
    remove_server,
    server_from_dict,
    server_to_dict,
    set_server_enabled,
    upsert_server,
    validate_server_name,
)
from .skills import discover_skills
from .profile_views import profile_to_dict
from .model_profiles import normalize_thinking
from .session_views import saved_run_summary
from .tool_report import tools_report
from .mcp_report import mcp_entry_dict, mcp_list_payload, mcp_status_map as _mcp_status_map
from .resources import (
    PROMPT_KIND,
    SKILL_KIND,
    TOOL_KIND,
    ManagedResource,
    ResourceKind,
    install_resource,
    install_resource_bytes,
    install_skill_source,
    list_resources,
    remove_resource,
    resolve_resource,
    resource_dir,
)
from .scaffold import ScaffoldError, create_user_tool
from .user_runtime import resolve_user_dir, user_extensions_dir
from .webui import ASSETS_DIR as _WEB_UI_ASSETS_DIR
from .webui import INDEX_FILE as _WEB_UI_INDEX_FILE

try:
    from fastapi import FastAPI, HTTPException, Query, Request, Response
    from fastapi.encoders import jsonable_encoder
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import (
        FileResponse,
        HTMLResponse,
        JSONResponse,
        RedirectResponse,
        StreamingResponse,
    )
    from fastapi.staticfiles import StaticFiles
    from pydantic import BaseModel, Field, SecretStr
except ImportError as exc:  # pragma: no cover - exercised via CLI guard
    raise RuntimeError(
        "FastAPI support is not installed. Install `pyagent-harness[api]` "
        "or install `fastapi` and `uvicorn` to use `pyagent serve`."
    ) from exc


class McpServerAuthRequest(BaseModel):
    """Per-run HTTP headers for one configured MCP server."""

    headers: dict[str, SecretStr] = Field(default_factory=dict)

    class Config:
        extra = "forbid"


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    resume_from_run_id: UUID | None = None
    messages: list[dict[str, Any]] = Field(default_factory=list)
    profile: str | None = None
    model: str | None = None
    cwd: str | None = None
    skills: list[str] = Field(default_factory=list)
    generation: dict[str, Any] | None = None
    mcp_auth: dict[str, McpServerAuthRequest] = Field(default_factory=dict)


class ChatResponse(BaseModel):
    run_id: str | None = None
    parent_run_id: str | None = None
    log_saved: bool = False
    warnings: list[str] = Field(default_factory=list)
    response: str
    thinking: str = ""
    profile: str
    provider: str
    api_mode: str
    model: str
    messages: list[dict]
    context_files: list[str] = Field(default_factory=list)
    generation: dict[str, Any] = Field(default_factory=dict)


class StrictRequestModel(BaseModel):
    class Config:
        extra = "forbid"


class AgentDefinitionFields(StrictRequestModel):
    description: str = ""
    profile: str | None = None
    model: str | None = None
    prompt: str | None = None
    skills: list[str] = Field(default_factory=list)
    tools: list[str] | None = None
    workspace: str | None = None
    max_iterations: int | None = None
    labels: dict[str, str] = Field(default_factory=dict)
    capabilities: list[str] = Field(default_factory=list)
    generation: dict[str, Any] | None = None


class AgentDefinitionCreateRequest(AgentDefinitionFields):
    name: str = Field(..., min_length=1)


class AgentDefinitionUpdateRequest(StrictRequestModel):
    description: str | None = None
    profile: str | None = None
    model: str | None = None
    prompt: str | None = None
    skills: list[str] | None = None
    tools: list[str] | None = None
    workspace: str | None = None
    max_iterations: int | None = None
    labels: dict[str, str] | None = None
    capabilities: list[str] | None = None
    generation: dict[str, Any] | None = None


class AgentDefinitionResponse(AgentDefinitionFields):
    schema_version: int
    name: str
    revision: int
    created_at: str
    updated_at: str


class AgentDefinitionListResponse(BaseModel):
    root: str
    agents: list[AgentDefinitionResponse]


class AgentDefinitionRevisionsResponse(BaseModel):
    name: str
    revisions: list[AgentDefinitionResponse]


class AgentDefinitionValidationResponse(BaseModel):
    name: str
    revision: int
    valid: bool
    errors: list[str]
    warnings: list[str]
    resolved: dict[str, Any]


class AgentDefinitionRunRequest(StrictRequestModel):
    message: str = Field(..., min_length=1)
    resume_from_run_id: UUID | None = None
    messages: list[dict[str, Any]] = Field(default_factory=list)
    revision: int | None = None
    cwd: str | None = None
    generation: dict[str, Any] | None = None
    mcp_auth: dict[str, McpServerAuthRequest] = Field(default_factory=dict)


class AgentDefinitionValidateRequest(StrictRequestModel):
    mcp_auth: dict[str, McpServerAuthRequest] = Field(default_factory=dict)


class AgentDefinitionRunResponse(ChatResponse):
    agent: str
    revision: int


class SavedRunSummary(BaseModel):
    run_id: str
    parent_run_id: str | None = None
    conversation_id: str | None = None
    timestamp: str
    prompt_preview: str
    outcome: str
    resumable: bool
    reason: str
    profile: str | None = None
    model: str | None = None
    workspace: str | None = None
    agent: str | None = None
    agent_revision: int | None = None
    warnings: list[str] = Field(default_factory=list)


class SavedRunDetail(SavedRunSummary):
    messages: list[dict[str, Any]] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)


class SavedRunListResponse(BaseModel):
    runs: list[SavedRunSummary]
    total: int
    unavailable_count: int
    offset: int
    limit: int


class VersionResponse(BaseModel):
    version: str


class ProfileCreateRequest(StrictRequestModel):
    name: str = Field(..., min_length=1)
    provider: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    base_url: str | None = None
    api_mode: str = "chat_completions"
    thinking: str | None = None
    api_key: str | None = Field(default=None, repr=False)
    api_key_env: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    httpx_kwargs: dict[str, Any] = Field(default_factory=dict)
    make_default: bool = False
    generation: dict[str, Any] | None = None


class ProfileUpdateRequest(StrictRequestModel):
    provider: str | None = None
    model: str | None = None
    base_url: str | None = None
    api_mode: str | None = None
    thinking: str | None = None
    api_key: str | None = Field(default=None, repr=False)
    api_key_env: str | None = None
    headers: dict[str, str] | None = None
    httpx_kwargs: dict[str, Any] | None = None
    generation: dict[str, Any] | None = None


class ProfileResponse(BaseModel):
    name: str
    provider: str
    api_mode: str
    thinking: str = "off"
    model: str
    base_url: str
    api_key_env: str | None = None
    has_inline_api_key: bool = False
    headers: dict[str, str] = Field(default_factory=dict)
    redacted_headers: list[str] = Field(default_factory=list)
    httpx_kwargs: dict[str, Any] = Field(default_factory=dict)
    generation: dict[str, Any] = Field(default_factory=dict)
    is_default: bool = False


class ProfileListResponse(BaseModel):
    path: str
    default_profile: str
    effective_default_profile: str
    default_overridden_by_env: bool
    profiles: list[ProfileResponse]


class ProfileActionResponse(BaseModel):
    message: str
    profile: str
    default_profile: str


class ProfileModelsResponse(BaseModel):
    profile: str
    models: list[str]


class ResourceItem(BaseModel):
    label: str
    path: str


class ResourceListResponse(BaseModel):
    kind: str
    root: str
    items: list[ResourceItem]


class ResourceInstallResponse(BaseModel):
    kind: str
    label: str
    path: str
    bytes_written: int
    message: str


class ResourceContentResponse(BaseModel):
    kind: str
    label: str
    path: str
    content: str


class ResourceActionResponse(BaseModel):
    message: str
    path: str | None = None


class PromptUseResponse(BaseModel):
    message: str
    source: str
    destination: str


class SkillInfo(BaseModel):
    id: str
    scope: str
    label: str
    title: str
    preview: str
    path: str
    description: str = ""
    trust: str = "user"
    diagnostics: list[str] = []
    error: str | None = None


class SkillsResponse(BaseModel):
    cwd: str
    user_dir: str
    skills: list[SkillInfo]
    diagnostics: list[str] = []


class ToolRunnerInfo(BaseModel):
    name: str
    available: bool | None = None
    message: str | None = None


class ToolInfo(BaseModel):
    name: str
    origin: str
    source: str | None = None
    description: str | None = None
    parameters: dict[str, Any] | None = None


class ToolFileInfo(BaseModel):
    label: str
    path: str
    disabled: bool = False


class ExternalToolProblem(BaseModel):
    script_path: str
    error: str | None = None


class ExternalToolDisabled(BaseModel):
    script_path: str


class ToolCollisionResponse(BaseModel):
    name: str
    external_path: str | None = None
    loser_origin: str | None = None


class ToolsResponse(BaseModel):
    tools_enabled: bool
    builtin_tools_enabled: bool
    user_tools_enabled: bool
    user_dir: str
    runner: ToolRunnerInfo
    builtin: list[ToolInfo]
    external: list[ToolInfo]
    files: list[ToolFileInfo]
    broken: list[ExternalToolProblem] = Field(default_factory=list)
    disabled: list[ExternalToolDisabled] = Field(default_factory=list)
    collisions: list[ToolCollisionResponse] = Field(default_factory=list)
    discovery_error: str | None = None
    mcp: list[ToolInfo] = Field(default_factory=list)
    mcp_error: str | None = None


class McpServerRequest(StrictRequestModel):
    """MCP server fields. Omitted fields are preserved on update; explicit
    ``null`` clears them. ``env``/``headers`` replace the whole mapping."""

    command: str | None = None
    args: list[str] | None = None
    env: dict[str, str] | None = None
    cwd: str | None = None
    url: str | None = None
    headers: dict[str, str] | None = None
    enabled: bool | None = None
    require_per_run_auth: bool | None = None


class McpServerCreateRequest(McpServerRequest):
    name: str = Field(..., min_length=1, max_length=32)


class McpServerEntry(BaseModel):
    name: str
    transport: str
    enabled: bool
    require_per_run_auth: bool = False
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    cwd: str | None = None
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    missing_env: list[str] = Field(default_factory=list)
    status: str = "unknown"
    tool_count: int = 0
    tools: list[str] = Field(default_factory=list)
    error: str | None = None


class McpListResponse(BaseModel):
    enabled: bool
    config_path: str
    servers: list[McpServerEntry] = Field(default_factory=list)
    error: str | None = None


class McpTestResponse(BaseModel):
    server: str
    ok: bool
    transport: str | None = None
    latency_ms: int | None = None
    tool_count: int = 0
    tools: list[str] = Field(default_factory=list)
    error: str | None = None


class CreateToolRequest(BaseModel):
    name: str = Field(..., min_length=1)


class ToolPathResponse(BaseModel):
    name: str
    path: str


class ExtensionItem(BaseModel):
    name: str
    state: str
    path: str


class ExtensionsResponse(BaseModel):
    user_dir: str
    extensions_dir: str
    enabled: list[ExtensionItem]
    disabled: list[ExtensionItem]


class ExtensionNewRequest(BaseModel):
    name: str = Field(..., min_length=1)
    url: str | None = None


@dataclass(frozen=True, slots=True)
class _ParsedInstallRequest:
    source_url: str | None
    upload_bytes: bytes | None
    upload_name: str | None
    name: str | None
    force: bool


app = FastAPI(title="PyAgent API")
_PROFILE_STORE_LOCK = threading.RLock()

SERVER_API_KEY_ENV = "PYAGENT_SERVER_API_KEY"
_PUBLIC_EXACT_PATHS = frozenset({
    "/",
    "/health",
    "/docs",
    "/docs/oauth2-redirect",
    "/redoc",
    "/openapi.json",
})


def _configured_server_api_key() -> str | None:
    """Return the configured server key; unset and empty both disable auth."""
    value = os.environ.get(SERVER_API_KEY_ENV)
    return value if value else None


def _is_public_server_path(path: str) -> bool:
    """Public UI/docs paths; every other route is protected by default."""
    normalized = path.rstrip("/") or "/"
    if normalized in _PUBLIC_EXACT_PATHS:
        return True
    return normalized == "/ui" or normalized.startswith("/ui/")


def _has_valid_server_api_key(header: str | None, expected: str) -> bool:
    if not header:
        return False
    parts = header.split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return False
    supplied = parts[1].strip()
    if not supplied:
        return False
    return secrets.compare_digest(
        supplied.encode("utf-8"), expected.encode("utf-8")
    )


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Keep request-body secrets out of validation error responses."""
    errors = []
    for error in exc.errors():
        cleaned = {
            key: value for key, value in error.items()
            if key not in {"input", "ctx"}
        }
        location = cleaned.get("loc", ())
        if "mcp_auth" in location:
            cleaned["msg"] = "Invalid MCP authentication payload."
        errors.append(cleaned)
    return JSONResponse(
        status_code=422,
        content={"detail": jsonable_encoder(errors)},
    )


@app.middleware("http")
async def require_server_api_key(request: Request, call_next):
    """Gate API requests when PYAGENT_SERVER_API_KEY is configured.

    The static browser shell, its assets, health checks, and API documentation
    remain public. The shell cannot read server data without calling a
    protected API route. Unknown paths are denied by default so newly added
    endpoints cannot accidentally become public.
    """
    expected = _configured_server_api_key()
    if expected is None or _is_public_server_path(request.url.path):
        return await call_next(request)
    if _has_valid_server_api_key(request.headers.get("Authorization"), expected):
        return await call_next(request)
    return JSONResponse(
        status_code=401,
        content={"detail": "Missing or invalid API key."},
        headers={"WWW-Authenticate": 'Bearer realm="pyagent"'},
    )


if _WEB_UI_ASSETS_DIR.is_dir():
    app.mount(
        "/ui/assets",
        StaticFiles(directory=str(_WEB_UI_ASSETS_DIR)),
        name="webui-assets",
    )


@app.get("/", include_in_schema=False)
def web_ui_root() -> RedirectResponse:
    return RedirectResponse(url="/ui/")


@app.get("/ui", include_in_schema=False)
def web_ui_redirect() -> RedirectResponse:
    return RedirectResponse(url="/ui/")


@app.get("/ui/", include_in_schema=False)
def web_ui_index():
    if not _WEB_UI_INDEX_FILE.is_file():
        return HTMLResponse(
            status_code=503,
            content=(
                "<h1>PyAgent UI is not built</h1>"
                "<p>Run <code>cd web &amp;&amp; npm install &amp;&amp; npm run build</code> "
                "and restart <code>pyagent serve</code>.</p>"
            ),
        )
    return FileResponse(
        str(_WEB_UI_INDEX_FILE),
        media_type="text/html",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/ui/{path:path}", include_in_schema=False)
def web_ui_fallback(path: str):
    if path == "assets" or path.startswith("assets/"):
        raise HTTPException(status_code=404, detail="UI asset not found")
    return web_ui_index()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/version", response_model=VersionResponse)
def version() -> VersionResponse:
    from .main import get_version

    return VersionResponse(version=get_version())


@app.get("/profiles", response_model=ProfileListResponse)
def list_profiles() -> ProfileListResponse:
    store = _load_profile_store_or_400()
    config = AppConfig.from_env()
    effective_default = config.default_profile or store.default_profile
    return ProfileListResponse(
        path=store.path,
        default_profile=store.default_profile,
        effective_default_profile=effective_default,
        default_overridden_by_env=config.default_profile is not None,
        profiles=[
            _profile_response(store.get(name), store.default_profile)
            for name in store.names()
        ],
    )


@app.post("/profiles", response_model=ProfileResponse, status_code=201)
def create_profile(request: ProfileCreateRequest) -> ProfileResponse:
    from .model_profiles import (
        ModelProfile,
        default_base_url_for_provider,
        normalize_model_profile,
        update_profile_store,
    )

    name = _normalize_profile_api_name(request.name)
    try:
        base_url = request.base_url or default_base_url_for_provider(
            request.provider
        )
        profile = normalize_model_profile(
            ModelProfile(
                name=name,
                provider=request.provider,
                model=request.model,
                base_url=base_url,
                api_mode=request.api_mode,
                thinking=normalize_thinking(request.thinking),
                api_key=request.api_key,
                api_key_env=request.api_key_env,
                headers=request.headers,
                httpx_kwargs=request.httpx_kwargs,
                generation=request.generation or {},
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    with _PROFILE_STORE_LOCK:
        store = _load_profile_store_or_400()
        if name in store.profiles:
            raise HTTPException(
                status_code=409,
                detail=f"A profile named {name!r} already exists.",
            )
        update_profile_store(
            store, profile, make_default=request.make_default)
        _save_profile_store_or_400(store)
    return _profile_response(profile, store.default_profile)


@app.get("/profiles/{name}/models", response_model=ProfileModelsResponse)
def list_profile_models(name: str) -> ProfileModelsResponse:
    from .llm_client import build_chat_client

    profile = _get_profile_or_404(name)
    try:
        profile.resolved_api_key()
        client = build_chat_client(
            profile, timeout=AppConfig.from_env().request_timeout)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        result = client.list_models()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    finally:
        client.close()
    if not isinstance(result, dict):
        raise HTTPException(
            status_code=502,
            detail="The model endpoint returned an invalid model listing.",
        )
    if result.get("error"):
        raise HTTPException(status_code=502, detail=str(result["error"]))
    models = [
        str(model)
        for model in result.get("models", [])
        if isinstance(model, str) and model
    ]
    return ProfileModelsResponse(
        profile=profile.name,
        models=list(dict.fromkeys(models)),
    )


@app.post("/profiles/{name}/default", response_model=ProfileResponse)
def make_profile_default(name: str) -> ProfileResponse:
    from .model_profiles import set_default_profile

    normalized_name = _normalize_profile_api_name(name)
    with _PROFILE_STORE_LOCK:
        store = _load_profile_store_or_400()
        if normalized_name not in store.profiles:
            _raise_profile_not_found(normalized_name, store)
        set_default_profile(store, normalized_name)
        _save_profile_store_or_400(store)
    return _profile_response(store.get(normalized_name), store.default_profile)


@app.get("/profiles/{name}", response_model=ProfileResponse)
def get_profile(name: str) -> ProfileResponse:
    store = _load_profile_store_or_400()
    normalized_name = _normalize_profile_api_name(name)
    if normalized_name not in store.profiles:
        _raise_profile_not_found(normalized_name, store)
    return _profile_response(store.get(normalized_name), store.default_profile)


@app.put("/profiles/{name}", response_model=ProfileResponse)
def update_profile(
    name: str,
    request: ProfileUpdateRequest,
) -> ProfileResponse:
    from .model_profiles import (
        ModelProfile,
        normalize_model_profile,
        update_profile_store,
    )

    normalized_name = _normalize_profile_api_name(name)
    changes = _model_payload(request, exclude_unset=True)
    with _PROFILE_STORE_LOCK:
        store = _load_profile_store_or_400()
        if normalized_name not in store.profiles:
            _raise_profile_not_found(normalized_name, store)
        current = store.get(normalized_name)
        values: dict[str, Any] = {
            "provider": current.provider,
            "model": current.model,
            "base_url": current.base_url,
            "api_mode": current.api_mode,
            "thinking": current.thinking,
            "api_key": current.api_key,
            "api_key_env": current.api_key_env,
            "headers": current.headers,
            "httpx_kwargs": current.httpx_kwargs,
        }
        for field_name in ("provider", "model", "base_url", "api_mode", "thinking"):
            if field_name in changes and changes[field_name] is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"Profile field '{field_name}' cannot be null.",
                )
        for field_name in ("headers", "httpx_kwargs"):
            if field_name in changes and changes[field_name] is None:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Profile field '{field_name}' cannot be null; "
                        "use an empty object to clear it."
                    ),
                )
        changes = dict(changes)
        if "generation" in changes:
            delta = changes.pop("generation")
            if delta is None or delta == {}:
                # Explicit null or empty object clears the stored generation.
                values["generation"] = {}
            else:
                try:
                    delta = normalize_generation(
                        delta, source="generation", allow_nulls=True)
                except GenerationError as exc:
                    raise HTTPException(
                        status_code=400, detail=str(exc)) from exc
                merged_generation, _ = merge_generation(
                    ("profile", dict(current.generation)), ("profile", delta))
                values["generation"] = merged_generation
        values.update(changes)
        try:
            profile = normalize_model_profile(
                ModelProfile(name=normalized_name, **values)
            )
            update_profile_store(store, profile)
            _save_profile_store_or_400(store)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _profile_response(profile, store.default_profile)


@app.delete("/profiles/{name}", response_model=ProfileActionResponse)
def delete_profile(name: str) -> ProfileActionResponse:
    from .model_profiles import remove_profile

    normalized_name = _normalize_profile_api_name(name)
    with _PROFILE_STORE_LOCK:
        store = _load_profile_store_or_400()
        if normalized_name not in store.profiles:
            _raise_profile_not_found(normalized_name, store)
        try:
            remove_profile(store, normalized_name)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        _save_profile_store_or_400(store)
    return ProfileActionResponse(
        message=f"Removed profile {normalized_name!r}.",
        profile=normalized_name,
        default_profile=store.default_profile,
    )


def _session_store_or_403():
    from .session_store import SessionStore

    config = AppConfig.from_env()
    if not config.session_api_enabled:
        raise HTTPException(status_code=403, detail=(
            "Saved-session API access is disabled. Set PYAGENT_SESSION_API=on "
            "on the trusted server to enable browsing and resumption."
        ))
    return SessionStore(config.user_dir)


def _saved_run_or_error(store, run_id: str, *, completed: bool = False):
    from .session_store import SessionError, SessionNotFoundError

    try:
        return store.load(run_id) if completed else store.inspect(run_id)
    except SessionNotFoundError as exc:
        raise HTTPException(
            status_code=404, detail="Saved checkpoint not found.") from exc
    except SessionError as exc:
        # Filesystem diagnostics can contain server-local paths. Keep them local.
        raise HTTPException(
            status_code=409, detail="Saved checkpoint is invalid, unavailable, or not resumable.") from exc


def _saved_run_summary(saved) -> SavedRunSummary:
    return SavedRunSummary(**saved_run_summary(saved))


@app.get("/sessions", response_model=SavedRunListResponse)
def list_saved_runs(
    response: Response,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
) -> SavedRunListResponse:
    from .session_store import SessionError

    store = _session_store_or_403()
    response.headers["Cache-Control"] = "no-store"
    try:
        all_runs = store.list()
    except (SessionError, OSError) as exc:
        raise HTTPException(
            status_code=409, detail="Saved-session listing is unavailable; inspect server logs locally.") from exc
    runs = list(
        {run.run_id: run for run in all_runs if run.run_id is not None}.values())
    return SavedRunListResponse(
        runs=[_saved_run_summary(run) for run in runs[offset:offset + limit]],
        total=len(runs), unavailable_count=len(all_runs) - len(runs),
        offset=offset, limit=limit,
    )


@app.get("/sessions/capabilities")
def saved_session_capabilities(response: Response) -> dict[str, bool]:
    """Safe feature negotiation; no log discovery or contents are exposed."""
    response.headers["Cache-Control"] = "no-store"
    return {"resume_supported": True, "enabled": AppConfig.from_env().session_api_enabled}


@app.get("/sessions/{run_id}", response_model=SavedRunDetail)
def get_saved_run(run_id: UUID, response: Response) -> SavedRunDetail:
    store = _session_store_or_403()
    response.headers["Cache-Control"] = "no-store"
    saved = _saved_run_or_error(store, str(run_id))
    # Expose only intentional runtime fields, not raw log/config metadata.
    summary = _saved_run_summary(saved)
    skills = saved.metadata.get("skills", [])
    return SavedRunDetail(
        **_model_payload(summary), messages=saved.messages,
        skills=[key for key in skills if isinstance(
            key, str)] if isinstance(skills, list) else [],
    )


def _apply_request_generation(agent: Any, request: Any):
    """Apply a per-run generation override as the top (session) layer."""
    delta = getattr(request, "generation", None)
    if delta is None:
        return agent
    try:
        agent.set_generation(delta)
    except Exception as exc:
        _close_agent_quietly(agent)
        raise HTTPException(
            status_code=400, detail=f"Invalid generation override: {exc}") from exc
    return agent


def _mcp_auth_payload(request: Any) -> dict[str, dict[str, dict[str, str]]]:
    """Extract secret header values from a request without logging them."""
    raw = getattr(request, "mcp_auth", None) or {}
    payload: dict[str, dict[str, dict[str, str]]] = {}
    for server, auth in raw.items():
        if isinstance(auth, dict):
            headers_raw = auth.get("headers", {})
        else:
            headers_raw = getattr(auth, "headers", {})
        headers: dict[str, str] = {}
        for header_name, value in (headers_raw or {}).items():
            if isinstance(value, SecretStr):
                headers[str(header_name)] = value.get_secret_value()
            else:
                headers[str(header_name)] = value
        payload[str(server)] = {"headers": headers}
    return payload


def _enforce_required_mcp_auth(mcp_auth: dict[str, Any]) -> None:
    """Fail before execution when a required per-run auth server is omitted."""
    from .mcp_config import McpConfigError, load_mcp_config

    config = AppConfig.from_env()
    if not getattr(config, "mcp_enabled", True):
        return
    try:
        parsed = load_mcp_config(user_dir=config.user_dir)
    except McpConfigError:
        # Normal agent construction reports malformed configuration.
        return
    missing = [
        server.name for server in parsed.servers
        if server.enabled and server.require_per_run_auth
        and server.name not in mcp_auth
    ]
    if missing:
        raise HTTPException(
            status_code=400,
            detail=(
                "MCP server(s) require per-run authentication: "
                + ", ".join(missing)
            ),
        )


def _prepare_request_agent(request, *, name: str | None = None):
    """Construct history OR restore a checkpoint; never mix the two modes."""
    from .agent_definitions import AgentDefinitionError, build_agent_from_definition
    from .main import build_agent_for_request
    from .resume import restore_session
    from .session_store import SessionError, SessionNotFoundError

    agent = None
    mcp_auth = _mcp_auth_payload(request)
    _enforce_required_mcp_auth(mcp_auth)
    auth_kwargs: dict[str, Any] = {}
    if mcp_auth:
        auth_kwargs = {"mcp_auth": mcp_auth, "strict_mcp_auth": True}
    try:
        if request.resume_from_run_id is None:
            extra = {}
            if name is None:
                agent = build_agent_for_request(
                    profile=request.profile, model=request.model,
                    cwd=request.cwd, skills=request.skills,
                    **auth_kwargs)
            else:
                agent, definition, _ = build_agent_from_definition(
                    name,
                    revision=request.revision,
                    cwd=request.cwd,
                    **auth_kwargs,
                )
                extra = {"agent": definition.name,
                         "revision": definition.revision}
            agent.load_messages(request.messages)
            agent = _apply_request_generation(agent, request)
            return agent, extra

        store = _session_store_or_403()
        fields = getattr(request, "model_fields_set", None)
        if fields is None:
            fields = request.__fields_set__
        if fields.intersection({"messages", "skills"}):
            raise HTTPException(
                status_code=400, detail="resume_from_run_id cannot be combined with messages or skills, even empty values.")
        run_id = str(request.resume_from_run_id)
        saved = _saved_run_or_error(store, run_id, completed=True)
        if saved.metadata.get("agent") != name:
            raise HTTPException(
                status_code=409, detail="Checkpoint runtime does not match this route; use its saved named-agent route or /run for ad hoc checkpoints.")
        if name is not None:
            if request.cwd is not None:
                raise HTTPException(
                    status_code=400, detail="Named checkpoint workspace cannot be overridden.")
            if request.revision is not None and request.revision != saved.metadata.get("agent_revision"):
                raise HTTPException(
                    status_code=409, detail="Requested revision does not match the checkpoint.")
        restored = restore_session(
            run_id, store=store,
            profile=request.profile if name is None else None,
            model=request.model if name is None else None,
            cwd=request.cwd if name is None else None,
            **auth_kwargs,
        )
        agent = restored.agent
        agent = _apply_request_generation(agent, request)
        # Recheck the loaded snapshot, not just the earlier inspection.
        definition = restored.definition
        if (definition.name if definition else None) != name or (
            name is not None and request.revision is not None and request.revision != definition.revision
        ):
            raise HTTPException(
                status_code=409, detail="Checkpoint runtime changed during restoration.")
        extra = {"parent_run_id": run_id, "warnings": [restored.notice()]}
        if definition is not None:
            extra.update(agent=definition.name, revision=definition.revision)
        return agent, extra
    except Exception as exc:
        _close_agent_quietly(agent)
        if isinstance(exc, HTTPException):
            raise
        if isinstance(exc, SessionNotFoundError):
            raise HTTPException(
                status_code=404, detail="Saved checkpoint not found.") from exc
        if isinstance(exc, SessionError):
            raise HTTPException(
                status_code=409, detail="Saved checkpoint cannot be restored with the current runtime.") from exc
        if isinstance(exc, AgentDefinitionError):
            status = 404 if "No agent definition" in str(exc) else 400
            raise HTTPException(status_code=status, detail=str(exc)) from exc
        if isinstance(exc, ValueError):
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        raise


@app.post("/run", response_model=ChatResponse)
def run(request: ChatRequest) -> ChatResponse:
    agent, extra = _prepare_request_agent(request)
    try:
        agent.load_extensions()
        run_id = prepare_run_id(agent, source="api")
        final_response = ""
        final_thinking = ""
        thinking_parts: list[str] = []
        for event in agent.run(request.message):
            if event.get("type") == "error":
                message = str(event.get("message") or "Agent run failed")
                raise HTTPException(status_code=502, detail=message)
            if event.get("type") == "thinking_delta":
                thinking_parts.append(str(event.get("delta", "")))
            if event.get("type") == "assistant_done":
                final_response = event.get("content", "")
                final_thinking = str(
                    event.get("thinking", "") or "".join(thinking_parts)
                )
                break
        else:
            raise HTTPException(
                status_code=500,
                detail="Agent run finished without a final assistant response.",
            )

    finally:
        agent.close(reason="api_request_complete")

    return ChatResponse(
        run_id=run_id, response=final_response, thinking=final_thinking,
        **_agent_runtime_data(agent, extra),
        log_saved=getattr(agent, "log_saved", False) is True,
        messages=agent.messages,
    )


@app.post("/run/stream")
def run_stream(
    request: ChatRequest,
    include_debug: bool = False,
) -> StreamingResponse:
    agent, extra = _prepare_request_agent(request)
    try:
        agent.load_extensions()
    except ValueError as exc:
        _close_agent_quietly(agent)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        _close_agent_quietly(agent)
        raise

    return _agent_streaming_response(
        agent, request.message, include_debug=include_debug, extra=extra,
    )


@app.get("/agents", response_model=AgentDefinitionListResponse)
def list_agent_definitions() -> AgentDefinitionListResponse:
    from .agent_definitions import AgentDefinitionError, AgentDefinitionStore

    store = AgentDefinitionStore()
    try:
        definitions = store.list()
    except AgentDefinitionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return AgentDefinitionListResponse(
        root=str(store.root),
        agents=[AgentDefinitionResponse(**item.to_dict())
                for item in definitions],
    )


@app.post("/agents", response_model=AgentDefinitionResponse, status_code=201)
def create_agent_definition(
    request: AgentDefinitionCreateRequest,
) -> AgentDefinitionResponse:
    from .agent_definitions import AgentDefinitionError, AgentDefinitionStore

    store = AgentDefinitionStore()
    try:
        definition = store.create(_model_payload(request))
    except AgentDefinitionError as exc:
        status = 409 if "already exists" in str(exc) else 400
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    return AgentDefinitionResponse(**definition.to_dict())


@app.get("/agents/{name}", response_model=AgentDefinitionResponse)
def get_agent_definition(
    name: str,
    revision: int | None = None,
) -> AgentDefinitionResponse:
    from .agent_definitions import AgentDefinitionError, AgentDefinitionStore

    try:
        definition = AgentDefinitionStore().get(name, revision=revision)
    except AgentDefinitionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return AgentDefinitionResponse(**definition.to_dict())


@app.get(
    "/agents/{name}/revisions",
    response_model=AgentDefinitionRevisionsResponse,
)
def list_agent_definition_revisions(name: str) -> AgentDefinitionRevisionsResponse:
    from .agent_definitions import AgentDefinitionError, AgentDefinitionStore

    try:
        revisions = AgentDefinitionStore().revisions(name)
    except AgentDefinitionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return AgentDefinitionRevisionsResponse(
        name=name,
        revisions=[AgentDefinitionResponse(
            **item.to_dict()) for item in revisions],
    )


@app.put("/agents/{name}", response_model=AgentDefinitionResponse)
def update_agent_definition(
    name: str,
    request: AgentDefinitionUpdateRequest,
) -> AgentDefinitionResponse:
    from .agent_definitions import AgentDefinitionError, AgentDefinitionStore

    changes = _model_payload(request, exclude_unset=True)
    try:
        definition = AgentDefinitionStore().update(name, changes)
    except AgentDefinitionError as exc:
        status = 404 if "No agent definition" in str(exc) else 400
        raise HTTPException(status_code=status, detail=str(exc)) from exc
    return AgentDefinitionResponse(**definition.to_dict())


@app.delete("/agents/{name}", response_model=ResourceActionResponse)
def delete_agent_definition(name: str) -> ResourceActionResponse:
    from .agent_definitions import AgentDefinitionError, AgentDefinitionStore

    try:
        removed = AgentDefinitionStore().delete(name)
    except AgentDefinitionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return ResourceActionResponse(
        message=f"Removed agent definition {removed}", path=str(removed)
    )


@app.post(
    "/agents/{name}/validate",
    response_model=AgentDefinitionValidationResponse,
)
def validate_stored_agent_definition(
    name: str,
    request: AgentDefinitionValidateRequest | None = None,
    revision: int | None = None,
    cwd: str | None = None,
) -> AgentDefinitionValidationResponse:
    from .agent_definitions import (
        AgentDefinitionError,
        AgentDefinitionStore,
        validate_agent_definition,
    )

    try:
        definition = AgentDefinitionStore().get(name, revision=revision)
    except AgentDefinitionError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    result = validate_agent_definition(
        definition,
        cwd=cwd,
        mcp_auth=_mcp_auth_payload(request),
        strict_mcp_auth=True,
    )
    return AgentDefinitionValidationResponse(
        name=definition.name,
        revision=definition.revision,
        **result.to_dict(),
    )


@app.post("/agents/{name}/run", response_model=AgentDefinitionRunResponse)
def run_agent_definition(
    name: str,
    request: AgentDefinitionRunRequest,
) -> AgentDefinitionRunResponse:
    agent, extra = _prepare_request_agent(request, name=name)
    final_response = ""
    try:
        agent.load_extensions()
        run_id = prepare_run_id(agent, source="api")
        final_thinking = ""
        thinking_parts = []
        for event in agent.run(request.message):
            if event.get("type") == "error":
                message = str(event.get("message") or "Agent run failed")
                raise HTTPException(status_code=502, detail=message)
            if event.get("type") == "thinking_delta":
                thinking_parts.append(str(event.get("delta", "")))
            if event.get("type") == "assistant_done":
                final_response = str(event.get("content", ""))
                final_thinking = str(
                    event.get("thinking", "") or "".join(thinking_parts)
                )
                break
        else:
            raise HTTPException(
                status_code=500,
                detail="Agent run finished without a final assistant response.",
            )
    finally:
        agent.close(reason="api_request_complete")

    return AgentDefinitionRunResponse(
        run_id=run_id, response=final_response, thinking=final_thinking,
        **_agent_runtime_data(agent, extra),
        log_saved=getattr(agent, "log_saved", False) is True,
        messages=agent.messages,
    )


@app.post("/agents/{name}/run/stream")
def run_agent_definition_stream(
    name: str,
    request: AgentDefinitionRunRequest,
    include_debug: bool = False,
) -> StreamingResponse:
    agent, extra = _prepare_request_agent(request, name=name)
    try:
        agent.load_extensions()
    except ValueError as exc:
        _close_agent_quietly(agent)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        _close_agent_quietly(agent)
        raise

    return _agent_streaming_response(
        agent, request.message, include_debug=include_debug, extra=extra,
    )


@app.get("/prompts", response_model=ResourceListResponse)
def list_prompts() -> ResourceListResponse:
    return _resource_list_response(PROMPT_KIND)


@app.post("/prompts/install", response_model=ResourceInstallResponse)
async def install_prompt(request: Request) -> ResourceInstallResponse:
    return await _install_managed_resource(PROMPT_KIND, request)


@app.post("/prompts/{name:path}/use", response_model=PromptUseResponse)
def use_prompt(name: str) -> PromptUseResponse:
    resource = _resolve_resource_or_404(PROMPT_KIND, name)
    config = AppConfig.from_env()
    destination = Path(config.system_prompt_path)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        tmp = destination.with_name(f".{destination.name}.tmp")
        shutil.copyfile(resource.path, tmp)
        shutil.move(str(tmp), str(destination))
    except OSError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not copy {resource.path} to {destination}: {exc}",
        ) from exc
    return PromptUseResponse(
        message=f"Copied prompt {resource.path} to active system prompt {destination}",
        source=str(resource.path),
        destination=str(destination),
    )


@app.get("/prompts/{name:path}", response_model=ResourceContentResponse)
def show_prompt(name: str) -> ResourceContentResponse:
    return _read_text_resource(PROMPT_KIND, name)


@app.delete("/prompts/{name:path}", response_model=ResourceActionResponse)
def delete_prompt(name: str) -> ResourceActionResponse:
    removed = _remove_resource_or_404(PROMPT_KIND, name)
    return ResourceActionResponse(message=f"Removed prompt {removed}", path=str(removed))


@app.get("/skills", response_model=SkillsResponse)
def list_skills(cwd: str | None = None) -> SkillsResponse:
    base_cwd = str(Path(cwd or os.getcwd()).expanduser().resolve())
    config = AppConfig.from_env()
    try:
        discovery = discover_skills(base_cwd, user_dir=config.user_dir,
                                    include_invalid=True)
    except OSError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return SkillsResponse(
        cwd=base_cwd,
        user_dir=str(resolve_user_dir(config.user_dir)),
        skills=[
            SkillInfo(
                id=skill.id,
                scope=skill.scope,
                label=skill.label,
                title=skill.title,
                preview=skill.preview,
                path=str(skill.path),
                description=skill.description,
                trust=skill.trust,
                diagnostics=list(skill.diagnostics),
                error=skill.error,
            )
            for skill in discovery.skills
        ],
        diagnostics=list(discovery.diagnostics),
    )


@app.post("/skills/install", response_model=ResourceInstallResponse)
async def install_skill(request: Request) -> ResourceInstallResponse:
    parsed = await _parse_install_request(request)
    try:
        if parsed.source_url is not None:
            result = install_skill_source(
                parsed.source_url, name=parsed.name, force=parsed.force)
        else:
            payload = parsed.upload_bytes or b""
            source_name = parsed.upload_name or "SKILL.md"
            with tempfile.NamedTemporaryFile(
                suffix="-" + Path(source_name).name, delete=False
            ) as handle:
                handle.write(payload)
                temp_path = Path(handle.name)
            try:
                result = install_skill_source(
                    str(temp_path), name=parsed.name, force=parsed.force)
            finally:
                temp_path.unlink(missing_ok=True)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return ResourceInstallResponse(
        kind=SKILL_KIND.name,
        label=result.destination.name,
        path=str(result.destination),
        bytes_written=result.bytes_written,
        message=(
            f"Installed skill `{result.destination.name}` to {result.destination} "
            f"({result.bytes_written} bytes)"
        ),
    )


@app.delete("/skills/{name:path}", response_model=ResourceActionResponse)
def delete_skill(name: str) -> ResourceActionResponse:
    target = _user_managed_resource_target(name, kind="skill")
    removed = _remove_resource_or_404(SKILL_KIND, target)
    return ResourceActionResponse(message=f"Removed skill {removed}", path=str(removed))


@app.get("/tools", response_model=ToolsResponse)
def list_tools() -> ToolsResponse:
    return ToolsResponse(**tools_report(AppConfig.from_env()))


@app.post("/tools/install", response_model=ResourceInstallResponse)
async def install_tool(request: Request) -> ResourceInstallResponse:
    return await _install_managed_resource(TOOL_KIND, request)


@app.post("/tools/new", response_model=ResourceActionResponse)
def new_tool(request: CreateToolRequest) -> ResourceActionResponse:
    config = AppConfig.from_env()
    try:
        created = create_user_tool(request.name, user_dir=config.user_dir)
    except ScaffoldError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ResourceActionResponse(
        message=f"Created starter tool at {created}",
        path=str(created),
    )


@app.get("/tools/{name:path}/path", response_model=ToolPathResponse)
def tool_path(name: str) -> ToolPathResponse:
    config = AppConfig.from_env()
    located = find_tool_script(name, user_dir=config.user_dir)
    if located is None:
        raise HTTPException(
            status_code=404,
            detail=f"No tool named {name!r} was found under {config.user_dir}/tools/.",
        )
    return ToolPathResponse(name=name, path=str(located))


@app.post("/tools/{name:path}/enable", response_model=ResourceActionResponse)
def enable_tool(name: str) -> ResourceActionResponse:
    return _move_tool(name, enable=True)


@app.post("/tools/{name:path}/disable", response_model=ResourceActionResponse)
def disable_tool(name: str) -> ResourceActionResponse:
    return _move_tool(name, enable=False)


@app.delete("/tools/{name:path}", response_model=ResourceActionResponse)
def delete_tool(name: str) -> ResourceActionResponse:
    removed = _remove_resource_or_404(TOOL_KIND, name)
    return ResourceActionResponse(message=f"Removed tool {removed}", path=str(removed))


# --- MCP (Model Context Protocol) management -------------------------------


def _mcp_entry(server, status) -> McpServerEntry:
    return McpServerEntry(**mcp_entry_dict(server, status))


def _load_mcp_or_400():
    try:
        return load_mcp_config()
    except McpConfigError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/mcp", response_model=McpListResponse)
def list_mcp_servers() -> McpListResponse:
    payload = mcp_list_payload(AppConfig.from_env())
    return McpListResponse(
        enabled=payload["enabled"],
        config_path=payload["config_path"],
        servers=[McpServerEntry(**entry) for entry in payload["servers"]],
        error=payload["error"],
    )


@app.post("/mcp", response_model=McpServerEntry, status_code=201)
def create_mcp_server(request: McpServerCreateRequest) -> McpServerEntry:
    config = AppConfig.from_env()
    try:
        name = validate_server_name(request.name)
    except McpConfigError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    parsed = _load_mcp_or_400()
    if parsed.get(name) is not None:
        raise HTTPException(
            status_code=409, detail=f"MCP server {name!r} already exists.")
    payload = request.model_dump(exclude_unset=True)
    payload.pop("name", None)
    payload.setdefault("enabled", True)
    try:
        server = server_from_dict(name, payload)
    except McpConfigError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    upsert_server(server, user_dir=config.user_dir)
    return _mcp_entry(server, None)


@app.get("/mcp/{name}", response_model=McpServerEntry)
def get_mcp_server(name: str) -> McpServerEntry:
    config = AppConfig.from_env()
    parsed = _load_mcp_or_400()
    server = parsed.get(name)
    if server is None:
        raise HTTPException(
            status_code=404, detail=f"No MCP server named {name!r}.")
    statuses, _ = _mcp_status_map(config)
    return _mcp_entry(server, statuses.get(name))


@app.put("/mcp/{name}", response_model=McpServerEntry)
def update_mcp_server(name: str, request: McpServerRequest) -> McpServerEntry:
    config = AppConfig.from_env()
    try:
        name = validate_server_name(name)
    except McpConfigError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    parsed = _load_mcp_or_400()
    existing = parsed.get(name)
    if existing is None:
        raise HTTPException(
            status_code=404, detail=f"No MCP server named {name!r}.")
    data = server_to_dict(existing)
    for field_name in (
        "command", "args", "env", "cwd", "url", "headers", "enabled",
        "require_per_run_auth",
    ):
        if field_name in request.model_fields_set:
            value = getattr(request, field_name)
            if value is None:
                data.pop(field_name, None)
            else:
                data[field_name] = value
    data = preserve_redacted_values(existing, data)
    try:
        server = server_from_dict(name, data)
    except McpConfigError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    upsert_server(server, user_dir=config.user_dir, replace=True)
    return _mcp_entry(server, None)


@app.delete("/mcp/{name}", response_model=ResourceActionResponse)
def delete_mcp_server(name: str) -> ResourceActionResponse:
    config = AppConfig.from_env()
    if not remove_server(name, user_dir=config.user_dir):
        raise HTTPException(
            status_code=404, detail=f"No MCP server named {name!r}.")
    return ResourceActionResponse(
        message=f"Removed MCP server `{name}`.",
        path=str(default_mcp_config_path(config.user_dir)),
    )


@app.post("/mcp/{name}/enable", response_model=McpServerEntry)
def enable_mcp_server(name: str) -> McpServerEntry:
    return _set_mcp_server_enabled(name, True)


@app.post("/mcp/{name}/disable", response_model=McpServerEntry)
def disable_mcp_server(name: str) -> McpServerEntry:
    return _set_mcp_server_enabled(name, False)


def _set_mcp_server_enabled(name: str, enabled: bool) -> McpServerEntry:
    config = AppConfig.from_env()
    try:
        updated = set_server_enabled(name, enabled, user_dir=config.user_dir)
    except McpConfigError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(
            status_code=404, detail=f"No MCP server named {name!r}.")
    return _mcp_entry(updated, None)


@app.post("/mcp/{name}/test", response_model=McpTestResponse)
def test_mcp_server_endpoint(name: str) -> McpTestResponse:
    config = AppConfig.from_env()
    parsed = _load_mcp_or_400()
    if parsed.get(name) is None:
        raise HTTPException(
            status_code=404, detail=f"No MCP server named {name!r}.")
    from .mcp_runtime import get_mcp_manager

    result = get_mcp_manager().test_server(
        name,
        user_dir=config.user_dir,
        timeout=config.mcp_connect_timeout,
    )
    return McpTestResponse(**result)


@app.get("/extensions", response_model=ExtensionsResponse)
def list_extensions() -> ExtensionsResponse:
    from .extensions.loader import _discover

    config = AppConfig.from_env()
    resolved_user_dir = resolve_user_dir(config.user_dir)
    ext_dir = user_extensions_dir(resolved_user_dir)
    disabled_dir = ext_dir / "disabled"
    enabled_names = _discover(ext_dir)
    disabled_names = _discover(disabled_dir)
    return ExtensionsResponse(
        user_dir=str(resolved_user_dir),
        extensions_dir=str(ext_dir),
        enabled=[
            ExtensionItem(
                name=name,
                state="enabled",
                path=str(_extension_path(ext_dir, name)),
            )
            for name in enabled_names
        ],
        disabled=[
            ExtensionItem(
                name=name,
                state="disabled",
                path=str(_extension_path(disabled_dir, name)),
            )
            for name in disabled_names
        ],
    )


@app.post("/extensions/new", response_model=ResourceActionResponse)
def new_extension(request: ExtensionNewRequest) -> ResourceActionResponse:
    from .extensions.manager import _cmd_new

    try:
        name = normalize_extension_name(request.name)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if request.url and not _is_http_url(request.url):
        raise HTTPException(
            status_code=400,
            detail="Extension repository URLs must use HTTP or HTTPS.",
        )
    message = _run_extension_action(
        lambda agent: _cmd_new(agent, name, request.url)
    )
    return ResourceActionResponse(message=message)


@app.post("/extensions/install", response_model=ResourceActionResponse)
async def install_extension(request: Request) -> ResourceActionResponse:
    parsed = await _parse_install_request(request)
    config = AppConfig.from_env()
    try:
        if parsed.source_url is not None:
            suffix = Path(parse.urlparse(
                parsed.source_url).path).suffix.lower()
            if suffix in {".py", ".zip"}:
                result = install_extension_url(
                    parsed.source_url,
                    name=parsed.name,
                    force=parsed.force,
                    user_dir=config.user_dir,
                )
            else:
                if parsed.force:
                    raise ValueError(
                        "Force replacement is supported for direct .py/.zip URLs and "
                        "uploads, not Git repository installs."
                    )
                if not parsed.name:
                    raise ValueError(
                        "Git repository extension installs require an explicit name."
                    )
                from .extensions.manager import _cmd_new

                repository_name = normalize_extension_name(parsed.name)
                message = _run_extension_action(
                    lambda agent: _cmd_new(
                        agent, repository_name, parsed.source_url
                    )
                )
                return ResourceActionResponse(message=message)
        else:
            result = install_extension_bytes(
                parsed.upload_bytes or b"",
                source_name=parsed.upload_name or "",
                name=parsed.name,
                force=parsed.force,
                user_dir=config.user_dir,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return ResourceActionResponse(
        message=(
            f"Installed extension `{result.name}` to {result.destination} "
            f"({result.bytes_written} bytes)"
        ),
        path=str(result.destination),
    )


@app.post("/extensions/{name}/enable", response_model=ResourceActionResponse)
def enable_extension(name: str) -> ResourceActionResponse:
    from .extensions.manager import _cmd_enable

    message = _run_extension_action(lambda agent: _cmd_enable(agent, name))
    return ResourceActionResponse(message=message)


@app.post("/extensions/{name}/disable", response_model=ResourceActionResponse)
def disable_extension(name: str) -> ResourceActionResponse:
    from .extensions.manager import _cmd_disable

    message = _run_extension_action(lambda agent: _cmd_disable(agent, name))
    return ResourceActionResponse(message=message)


@app.delete("/extensions/{name}", response_model=ResourceActionResponse)
def delete_extension(name: str) -> ResourceActionResponse:
    from .extensions.manager import _cmd_remove

    message = _run_extension_action(lambda agent: _cmd_remove(agent, name))
    return ResourceActionResponse(message=message)


def _close_agent_quietly(agent: Any | None) -> None:
    if agent is None:
        return
    try:
        agent.close(reason="api_request_complete")
    except Exception:
        pass


def _agent_runtime_data(
    agent: Any,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    profile = agent.current_profile()
    resolve_api_mode = getattr(profile, "resolved_api_mode", None)
    api_mode = (
        resolve_api_mode()
        if callable(resolve_api_mode)
        else str(getattr(profile, "api_mode", "chat_completions"))
    )
    effective_values = getattr(
        getattr(agent, "effective_generation", None), "values", None)
    generation = dict(effective_values) if isinstance(
        effective_values, dict) else {}
    data = {
        "profile": profile.name,
        "provider": profile.provider,
        "api_mode": api_mode,
        "model": profile.model,
        "context_files": list(agent.project_context_files),
        "generation": generation,
        **dict(extra or {}),
    }
    warnings = list(data.get("warnings") or [])
    agent_warnings = getattr(agent, "generation_warnings", [])
    if isinstance(agent_warnings, (list, tuple)):
        warnings.extend(str(item) for item in agent_warnings)
    data["warnings"] = list(dict.fromkeys(warnings))
    return data


def _agent_streaming_response(
    agent: Any,
    message: str,
    *,
    include_debug: bool,
    extra: dict[str, Any] | None = None,
) -> StreamingResponse:
    from .streaming import stream_agent_sse

    try:
        start_data = _agent_runtime_data(agent, extra)
    except Exception:
        _close_agent_quietly(agent)
        raise

    def completion_data(response: str) -> dict[str, Any]:
        return {
            "response": response,
            **_agent_runtime_data(agent, extra),
            "messages": copy.deepcopy(agent.messages),
            "log_saved": getattr(agent, "log_saved", False) is True,
        }

    return StreamingResponse(
        stream_agent_sse(
            agent,
            message,
            start_data=start_data,
            completion_data=completion_data,
            include_debug=include_debug,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def _normalize_profile_api_name(value: str) -> str:
    name = value.strip()
    if not name:
        raise HTTPException(
            status_code=400, detail="Profile name must not be empty.")
    if "/" in name or "\\" in name:
        raise HTTPException(
            status_code=400,
            detail="Profile names must not contain path separators.",
        )
    return name


def _load_profile_store_or_400():
    from .model_profiles import load_profile_store

    config = AppConfig.from_env()
    try:
        return load_profile_store(config.model_profiles_path)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _save_profile_store_or_400(store: Any) -> None:
    from .model_profiles import save_profile_store

    try:
        save_profile_store(store)
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _raise_profile_not_found(name: str, store: Any) -> None:
    available = ", ".join(store.names()) or "<none>"
    raise HTTPException(
        status_code=404,
        detail=f"Unknown profile '{name}'. Available profiles: {available}",
    )


def _get_profile_or_404(name: str):
    normalized_name = _normalize_profile_api_name(name)
    store = _load_profile_store_or_400()
    if normalized_name not in store.profiles:
        _raise_profile_not_found(normalized_name, store)
    return store.get(normalized_name)


def _profile_response(profile: Any, default_profile: str) -> ProfileResponse:
    return ProfileResponse(**profile_to_dict(profile, default_profile))


def _model_payload(model: BaseModel, *, exclude_unset: bool = False) -> dict[str, Any]:
    model_dump = getattr(model, "model_dump", None)
    if callable(model_dump):
        return model_dump(exclude_unset=exclude_unset)
    return model.dict(exclude_unset=exclude_unset)


def _resource_item(resource: ManagedResource) -> ResourceItem:
    return ResourceItem(label=resource.label, path=str(resource.path))


def _resource_list_response(kind: ResourceKind) -> ResourceListResponse:
    return ResourceListResponse(
        kind=kind.name,
        root=str(resource_dir(kind)),
        items=[_resource_item(resource) for resource in list_resources(kind)],
    )


def _resolve_resource_or_404(kind: ResourceKind, target: str) -> ManagedResource:
    resource = resolve_resource(kind, target)
    if resource is None:
        raise HTTPException(
            status_code=404,
            detail=f"No {kind.name} named {target!r} was found under {resource_dir(kind)}.",
        )
    return resource


def _remove_resource_or_404(kind: ResourceKind, target: str) -> Path:
    try:
        return remove_resource(kind, target)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


def _read_text_resource(kind: ResourceKind, target: str) -> ResourceContentResponse:
    resource = _resolve_resource_or_404(kind, target)
    try:
        content = resource.path.read_text(encoding="utf-8")
    except OSError as exc:
        raise HTTPException(
            status_code=400, detail=f"Could not read {resource.path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not read {resource.path} as UTF-8 text: {exc}",
        ) from exc
    return ResourceContentResponse(
        kind=kind.name,
        label=resource.label,
        path=str(resource.path),
        content=content,
    )


def _is_http_url(value: str) -> bool:
    return parse.urlparse(value).scheme.lower() in {"http", "https"}


def _parse_bool(value: Any, *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _optional_string(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


async def _parse_install_request(request: Request) -> _ParsedInstallRequest:
    content_type = request.headers.get(
        "content-type", "").split(";", 1)[0].strip().lower()
    if content_type in {"application/json", ""} or content_type.endswith("+json"):
        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"Invalid JSON body: {exc}") from exc
        if not isinstance(payload, dict):
            raise HTTPException(
                status_code=400, detail="Install request body must be a JSON object.")
        source_url = str(payload.get(
            "url") or payload.get("source") or "").strip()
        if not source_url:
            raise HTTPException(
                status_code=400,
                detail="JSON install requests must include an HTTP(S) URL in `url`.",
            )
        if not _is_http_url(source_url):
            raise HTTPException(
                status_code=400,
                detail="API installs accept only HTTP(S) URLs in JSON. Use multipart file upload for local files.",
            )
        return _ParsedInstallRequest(
            source_url=source_url,
            upload_bytes=None,
            upload_name=None,
            name=_optional_string(payload.get("name")),
            force=_parse_bool(payload.get("force")),
        )

    if content_type == "multipart/form-data":
        try:
            form = await request.form()
        except Exception as exc:
            raise HTTPException(
                status_code=400, detail=f"Could not parse multipart form: {exc}") from exc
        upload = form.get("file")
        if upload is None or not hasattr(upload, "read"):
            raise HTTPException(
                status_code=400,
                detail="Multipart install requests must include a file field named `file`.",
            )
        filename = str(getattr(upload, "filename", "") or "").strip()
        try:
            data = await upload.read()
        finally:
            close = getattr(upload, "close", None)
            if callable(close):
                await close()
        return _ParsedInstallRequest(
            source_url=None,
            upload_bytes=data,
            upload_name=filename,
            name=_optional_string(form.get("name")),
            force=_parse_bool(form.get("force")),
        )

    raise HTTPException(
        status_code=415,
        detail="Use application/json with an HTTP(S) `url`, or multipart/form-data with a `file` field.",
    )


async def _install_managed_resource(kind: ResourceKind, request: Request) -> ResourceInstallResponse:
    parsed = await _parse_install_request(request)
    try:
        if parsed.source_url is not None:
            result = install_resource(
                kind,
                parsed.source_url,
                name=parsed.name,
                force=parsed.force,
            )
        else:
            result = install_resource_bytes(
                kind,
                parsed.upload_bytes or b"",
                source_name=parsed.upload_name or "",
                name=parsed.name,
                force=parsed.force,
            )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    root = resource_dir(kind)
    try:
        label = result.destination.relative_to(root).as_posix()
    except ValueError:
        label = result.destination.name
    return ResourceInstallResponse(
        kind=kind.name,
        label=label,
        path=str(result.destination),
        bytes_written=result.bytes_written,
        message=(
            f"Installed {kind.name} `{result.destination.name}` to {result.destination} "
            f"({result.bytes_written} bytes)"
        ),
    )


def _user_managed_resource_target(target: str, *, kind: str) -> str:
    if target.startswith("project:"):
        raise HTTPException(
            status_code=400,
            detail=f"Only user-managed {kind}s can be removed through this endpoint.",
        )
    if target.startswith("user:"):
        return target.split(":", 1)[1]
    return target


def _move_tool(name: str, *, enable: bool) -> ResourceActionResponse:
    config = AppConfig.from_env()
    new_path, error = move_tool_script(
        name, user_dir=config.user_dir, enable=enable)
    if error or new_path is None:
        raise HTTPException(
            status_code=404, detail=error or "Unknown tool move error.")
    verb = "Enabled" if enable else "Disabled"
    return ResourceActionResponse(message=f"{verb} tool `{Path(new_path).name}` at {new_path}", path=str(new_path))


def _extension_path(ext_dir: Path, name: str) -> Path:
    for candidate in (ext_dir / name, ext_dir / f"{name}.py"):
        if candidate.exists():
            return candidate.resolve()
    return (ext_dir / name).resolve()


class _ExtensionApiBus:
    @staticmethod
    def loaded_extensions() -> list[str]:
        return []

    @staticmethod
    def clear() -> None:
        return None


class _ExtensionApiLog:
    @staticmethod
    def error(_message: str, _details: Any | None = None) -> None:
        return None


class _ExtensionApiAgent:
    def __init__(self) -> None:
        self.config = AppConfig.from_env()
        self.bus = _ExtensionApiBus()
        self._ext_log = _ExtensionApiLog()

    @staticmethod
    def _rebuild_external_tools() -> None:
        return None


def _extension_action_failed(message: str) -> bool:
    lowered = message.lower()
    failure_markers = (
        "already exists",
        "not found",
        "failed",
        "an error occurred",
        "cannot create",
        "subdirectory",
    )
    return any(marker in lowered for marker in failure_markers)


def _run_extension_action(action: Any) -> str:
    agent = _ExtensionApiAgent()
    try:
        message = str(action(agent))
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if _extension_action_failed(message):
        raise HTTPException(status_code=400, detail=message)
    return message


def create_app() -> Any:
    return app
