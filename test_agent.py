from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import socket
import sys
import tempfile
import textwrap
import time
import unittest
import zipfile

from typing import Any

from fastapi.testclient import TestClient

import openai
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from pyagent.agent import Agent
from pyagent.config import AppConfig
from pyagent.extensions.bus import Ctx, EventBus, NoOpLog
from pyagent.extensions.loader import (
    MAX_EXTENSION_SKILLS_CHARS,
    _discover,
    collect_skill_text,
    load_all,
    load_one,
    unload_one,
)
from pyagent.session_logger import SessionLogger
from pyagent.external_tools import (
    DEFAULT_DESCRIBE_TIMEOUT_SECONDS,
    DEFAULT_INVOKE_TIMEOUT_SECONDS,
    ExternalToolHandler,
    build_external_tool_specs,
    discover_external_tools,
)
from pyagent.llm_client import (
    OpenAICompatibleClient,
    OpenAIResponsesClient,
    OllamaClient,
    build_chat_client,
)
from pyagent.main import main as pyagent_main
from pyagent.model_profiles import (
    ModelProfile,
    load_profile_store,
    save_profile_store,
    update_profile_store,
)
from pyagent.project_context import (
    GLOBAL_SCOPE,
    PROJECT_SCOPE,
    discover_project_instruction_files,
    discover_user_global_instruction_files,
    load_full_context,
    load_project_context,
    resolve_available_skill,
)
from pyagent.skills import discover_skills
from pyagent.scaffold import ScaffoldError, create_user_tool
from pyagent.tools import (
    BUILTIN_ORIGIN,
    EXTERNAL_ORIGIN,
    MAX_TOOL_OUTPUT_CHARS,
    ToolRegistry,
    ToolSpec,
    _truncate,
    append_file,
    bash,
    create_default_tool_registry,
    edit_file,
    find_files,
    list_files,
    read_file,
    search_text,
    write_file,
)
# ... existing imports ...
from pyagent.ui import ChatMessage, PyAgentApp
from pyagent.user_runtime import RunnerStatus

from pyagent.main import build_agent_for_request, main as main_entry, run_single_shot
from urllib import error


def _decode_sse_events(body: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in body.replace("\r\n", "\n").split("\n\n"):
        data_lines = [
            line.partition(":")[2].lstrip()
            for line in block.splitlines()
            if line.startswith("data:")
        ]
        if data_lines:
            events.append(json.loads("\n".join(data_lines)))
    return events


# ... (all existing test classes) ...


class AgentDefinitionStoreTests(unittest.TestCase):
    def test_create_update_and_read_revision_history(self) -> None:
        from pyagent.agent_definitions import AgentDefinitionStore

        with tempfile.TemporaryDirectory() as td:
            store = AgentDefinitionStore(td)
            created = store.create(
                {
                    "name": "reviewer",
                    "description": "Reviews code",
                    "skills": ["review", "review"],
                    "tools": ["read_file", "search_text"],
                    "labels": {"team": "engineering"},
                }
            )
            updated = store.update(
                "reviewer", {"description": "Reviews Python code"}
            )

            self.assertEqual(created.revision, 1)
            self.assertEqual(created.skills, ("review",))
            self.assertEqual(updated.revision, 2)
            self.assertEqual(store.get("reviewer").description,
                             "Reviews Python code")
            self.assertEqual(
                store.get("reviewer", revision=1).description, "Reviews code")
            self.assertEqual(
                [item.revision for item in store.revisions("reviewer")], [1, 2]
            )
            self.assertTrue(
                (Path(td) / "agents" / ".revisions" /
                 "reviewer" / "00000002.json").is_file()
            )

            removed = store.delete("reviewer")
            self.assertEqual(removed.name, "reviewer.json")
            self.assertFalse(
                (Path(td) / "agents" / ".revisions" / "reviewer").exists())

    def test_rejects_bad_names_unknown_fields_and_invalid_iteration_limits(self) -> None:
        from pyagent.agent_definitions import AgentDefinitionError, AgentDefinitionStore

        with tempfile.TemporaryDirectory() as td:
            store = AgentDefinitionStore(td)
            with self.assertRaisesRegex(AgentDefinitionError, "Agent name"):
                store.create({"name": "../bad"})
            with self.assertRaisesRegex(AgentDefinitionError, "Unknown agent"):
                store.create({"name": "valid", "mystery": True})
            with self.assertRaisesRegex(AgentDefinitionError, "max_iterations"):
                store.create({"name": "valid", "max_iterations": 0})

    def test_validation_resolves_profile_skills_tools_and_workspace(self) -> None:
        from pyagent.agent_definitions import AgentDefinitionStore, validate_agent_definition

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            user_dir = base / "user"
            project = base / "project"
            project.mkdir()
            (user_dir / "skills" / "review").mkdir(parents=True)
            (user_dir / "skills" / "review" / "SKILL.md").write_text(
                "---\nname: review\ndescription: Review code changes carefully.\n---\n\nReview carefully.\n",
                encoding="utf-8",
            )
            profiles = base / "profiles.json"
            profiles.write_text(
                json.dumps(
                    {
                        "default_profile": "local",
                        "profiles": {
                            "local": {
                                "provider": "ollama",
                                "base_url": "http://localhost:11434",
                                "model": "test-model",
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            definition = AgentDefinitionStore(user_dir).create(
                {
                    "name": "reviewer",
                    "profile": "local",
                    "skills": ["review"],
                    "tools": ["read_file"],
                    "workspace": str(project),
                    "max_iterations": 3,
                }
            )
            config = AppConfig(
                model_profiles_path=str(profiles),
                system_prompt_path=str(base / "system_prompt.txt"),
                user_dir=str(user_dir),
                user_tools_enabled=False,
            )

            result = validate_agent_definition(definition, config=config)

            self.assertTrue(result.valid, result.errors)
            self.assertEqual(result.resolved["profile"]["model"], "test-model")
            self.assertEqual(result.resolved["skills"], ["user:review"])
            self.assertEqual(result.resolved["tools"], ["read_file"])
            self.assertEqual(
                result.resolved["workspace"], str(project.resolve()))
            self.assertEqual(result.resolved["max_iterations"], 3)

    def test_build_agent_enforces_tool_allowlist_and_workspace_boundary(self) -> None:
        from pyagent.agent_definitions import AgentDefinitionStore, build_agent_from_definition

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            user_dir = base / "user"
            project = base / "project"
            project.mkdir()
            profiles = base / "profiles.json"
            profiles.write_text(
                json.dumps(
                    {
                        "default_profile": "local",
                        "profiles": {
                            "local": {
                                "provider": "ollama",
                                "base_url": "http://localhost:11434",
                                "model": "test-model",
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            AgentDefinitionStore(user_dir).create(
                {
                    "name": "writer",
                    "profile": "local",
                    "tools": ["read_file", "write_file"],
                    "workspace": str(project),
                }
            )
            env = {
                "PYAGENT_USER_DIR": str(user_dir),
                "PYAGENT_MODEL_PROFILES_PATH": str(profiles),
                "PYAGENT_SYSTEM_PROMPT_PATH": str(base / "system_prompt.txt"),
                "PYAGENT_USER_TOOLS_ENABLED": "false",
            }
            with mock.patch.dict(os.environ, env):
                agent, definition, _ = build_agent_from_definition("writer")

            try:
                self.assertEqual(definition.revision, 1)
                self.assertEqual(set(agent.tool_registry.names()), {
                                 "read_file", "write_file"})
                result = agent.tool_registry.execute(
                    "write_file", {"path": "notes.txt", "content": "hello"}
                )
                self.assertIn("Successfully wrote", result)
                self.assertEqual(
                    (project / "notes.txt").read_text(encoding="utf-8"), "hello"
                )
                escaped = agent.tool_registry.execute(
                    "write_file", {"path": "../outside.txt", "content": "nope"}
                )
                self.assertIn("outside the agent workspace", escaped)
                self.assertFalse((base / "outside.txt").exists())
            finally:
                agent.client.close()


class ServerApiKeyTests(unittest.TestCase):
    def test_unset_and_empty_key_leave_server_open(self) -> None:
        from pyagent.api import create_app

        for env in ({}, {"PYAGENT_SERVER_API_KEY": ""}):
            with self.subTest(env=env), mock.patch.dict(os.environ, env, clear=True):
                client = TestClient(create_app())
                self.assertEqual(client.get("/version").status_code, 200)
                # Authentication is disabled, so request validation runs.
                self.assertEqual(
                    client.post("/run", json={}).status_code, 422)

    def test_ui_health_and_docs_are_public_when_key_is_required(self) -> None:
        from pyagent.api import create_app
        from pyagent.webui import ASSETS_DIR

        with mock.patch.dict(os.environ, {"PYAGENT_SERVER_API_KEY": "secret"}):
            client = TestClient(create_app())
            public_paths = (
                "/",
                "/ui",
                "/ui/",
                "/ui/client/route",
                "/ui/assets",
                "/health",
                "/health/",
                "/docs",
                "/docs/",
                "/docs/oauth2-redirect",
                "/redoc",
                "/redoc/",
                "/openapi.json",
            )
            for path in public_paths:
                with self.subTest(path=path):
                    response = client.get(path, follow_redirects=False)
                    self.assertNotEqual(response.status_code, 401)

            scripts = sorted(ASSETS_DIR.glob("*.js"))
            if scripts:
                response = client.get(f"/ui/assets/{scripts[0].name}")
                self.assertEqual(response.status_code, 200)

    def test_api_routes_require_bearer_key_by_default(self) -> None:
        from pyagent.api import create_app

        with mock.patch.dict(os.environ, {"PYAGENT_SERVER_API_KEY": "secret"}):
            client = TestClient(create_app())
            requests = (
                ("GET", "/version"),
                ("GET", "/profiles"),
                ("GET", "/sessions/capabilities"),
                ("GET", "/mcp"),
                ("POST", "/run"),
                ("GET", "/not-a-real-route"),
            )
            for method, path in requests:
                with self.subTest(path=path):
                    response = client.request(
                        method, path, json={
                            "message": "hi"} if method == "POST" else None
                    )
                    self.assertEqual(response.status_code, 401)
                    self.assertEqual(
                        response.json(), {"detail": "Missing or invalid API key."})
                    self.assertTrue(
                        response.headers["WWW-Authenticate"].startswith("Bearer"))

            # Query-string credentials are deliberately not accepted.
            self.assertEqual(
                client.get("/version?api_key=secret").status_code, 401)

    def test_valid_bearer_key_reaches_protected_routes(self) -> None:
        from pyagent.api import create_app

        with mock.patch.dict(os.environ, {"PYAGENT_SERVER_API_KEY": "secret"}):
            client = TestClient(create_app())
            for scheme in ("Bearer", "bearer"):
                with self.subTest(scheme=scheme):
                    response = client.get(
                        "/version",
                        headers={"Authorization": f"{scheme} secret"},
                    )
                    self.assertEqual(response.status_code, 200)
            response = client.get(
                "/sessions/capabilities",
                headers={"Authorization": "Bearer secret"},
            )
            self.assertEqual(response.status_code, 200)
            self.assertIn("resume_supported", response.json())

            for path in ("/run", "/run/stream"):
                response = client.post(
                    path, json={}, headers={"Authorization": "Bearer secret"})
                self.assertEqual(response.status_code, 422)

    def test_bad_credentials_do_not_reach_agent_construction(self) -> None:
        from pyagent.api import create_app

        with mock.patch.dict(os.environ, {"PYAGENT_SERVER_API_KEY": "secret"}):
            client = TestClient(create_app())
            with mock.patch("pyagent.main.build_agent_for_request") as build:
                for header in (
                    "Bearer wrong",
                    "Basic secret",
                    "Bearer",
                ):
                    with self.subTest(header=header):
                        response = client.post(
                            "/run",
                            json={"message": "hi"},
                            headers={"Authorization": header},
                        )
                        self.assertEqual(response.status_code, 401)
                build.assert_not_called()


class ApiTests(unittest.TestCase):
    def test_health_endpoint_returns_ok(self) -> None:
        from pyagent.api import create_app

        client = TestClient(create_app())

        response = client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_serve_exposes_packaged_web_ui(self) -> None:
        from pyagent.api import create_app
        from pyagent.webui import ASSETS_DIR

        client = TestClient(create_app())
        root = client.get("/", follow_redirects=False)
        ui = client.get("/ui/")
        assets = sorted(path for path in ASSETS_DIR.iterdir()
                        if path.is_file())

        self.assertEqual(root.status_code, 307)
        self.assertEqual(root.headers["location"], "/ui/")
        self.assertEqual(ui.status_code, 200)
        self.assertIn('id="app"', ui.text)
        self.assertIn('id="app"', client.get("/ui/conversations/local").text)
        self.assertTrue(assets)
        asset_response = client.get(f"/ui/assets/{assets[0].name}")
        self.assertEqual(asset_response.status_code, 200)
        self.assertEqual(client.get(
            "/ui/assets/does-not-exist.js").status_code, 404)
        self.assertEqual(client.get("/health").json(), {"status": "ok"})
        self.assertEqual(client.get("/docs").status_code, 200)

    def test_web_ui_returns_build_instructions_when_index_is_missing(self) -> None:
        from pyagent.api import create_app

        with mock.patch(
            "pyagent.api._WEB_UI_INDEX_FILE",
            Path("/definitely/missing/pyagent-webui-index.html"),
        ):
            response = TestClient(create_app()).get("/ui/")

        self.assertEqual(response.status_code, 503)
        self.assertIn("npm run build", response.text)

    def test_version_endpoint_returns_version(self) -> None:
        from pyagent.api import create_app

        client = TestClient(create_app())

        response = client.get("/version")

        self.assertEqual(response.status_code, 200)
        self.assertIn("version", response.json())

    def test_profile_api_lists_profiles_without_exposing_secrets(self) -> None:
        from pyagent.api import create_app

        with tempfile.TemporaryDirectory() as td:
            profile_path = Path(td) / "profiles.json"
            profile_path.write_text(
                json.dumps(
                    {
                        "default_profile": "local",
                        "profiles": {
                            "local": {
                                "provider": "ollama",
                                "model": "qwen",
                                "api_key": "do-not-return",
                                "headers": {
                                    "Authorization": "Bearer secret",
                                    "X-Project": "PyAgent",
                                },
                                "httpx_kwargs": {
                                    "verify": False,
                                    "auth": {"password": "hidden"},
                                },
                            },
                            "remote": {
                                "provider": "openai",
                                "model": "gpt-test",
                                "api_key_env": "OPENAI_API_KEY",
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            env = {
                "PYAGENT_MODEL_PROFILES_PATH": str(profile_path),
                "PYAGENT_PROFILE": "remote",
            }
            with mock.patch.dict(os.environ, env):
                response = TestClient(create_app()).get("/profiles")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["default_profile"], "local")
        self.assertEqual(payload["effective_default_profile"], "remote")
        self.assertTrue(payload["default_overridden_by_env"])
        local = next(
            profile for profile in payload["profiles"]
            if profile["name"] == "local"
        )
        self.assertTrue(local["has_inline_api_key"])
        self.assertNotIn("api_key", local)
        self.assertEqual(local["headers"], {"X-Project": "PyAgent"})
        self.assertEqual(local["redacted_headers"], ["Authorization"])
        self.assertEqual(local["httpx_kwargs"]["verify"], False)
        self.assertEqual(local["httpx_kwargs"]["auth"], "<redacted>")

    def test_profile_api_crud_default_and_partial_update(self) -> None:
        from pyagent.api import create_app

        with tempfile.TemporaryDirectory() as td:
            profile_path = Path(td) / "profiles.json"
            profile_path.write_text(
                json.dumps(
                    {
                        "default_profile": "local",
                        "profiles": {
                            "local": {
                                "provider": "ollama",
                                "model": "qwen",
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ,
                {"PYAGENT_MODEL_PROFILES_PATH": str(profile_path)},
            ):
                client = TestClient(create_app())
                created = client.post(
                    "/profiles",
                    json={
                        "name": "openai-mini",
                        "provider": "openai",
                        "api_mode": "responses",
                        "model": "gpt-4.1-mini",
                        "api_key": "inline-secret",
                        "headers": {"X-Project": "one"},
                    },
                )
                duplicate = client.post(
                    "/profiles",
                    json={
                        "name": "openai-mini",
                        "provider": "openai",
                        "model": "gpt-4.1-mini",
                    },
                )
                updated = client.put(
                    "/profiles/openai-mini",
                    json={
                        "model": "gpt-4.1",
                        "api_key": None,
                        "api_key_env": "OPENAI_API_KEY",
                    },
                )
                null_model = client.put(
                    "/profiles/openai-mini", json={"model": None}
                )
                default_delete = client.delete("/profiles/local")
                made_default = client.post("/profiles/openai-mini/default")
                removed = client.delete("/profiles/local")
                only_delete = client.delete("/profiles/openai-mini")
                missing = client.get("/profiles/missing")
                stored = load_profile_store(str(profile_path))

        self.assertEqual(created.status_code, 201)
        self.assertEqual(created.json()["provider"], "openai_compatible")
        self.assertEqual(
            created.json()["base_url"], "https://api.openai.com/v1"
        )
        self.assertEqual(duplicate.status_code, 409)
        self.assertEqual(updated.status_code, 200)
        self.assertEqual(updated.json()["model"], "gpt-4.1")
        self.assertFalse(updated.json()["has_inline_api_key"])
        self.assertEqual(updated.json()["api_key_env"], "OPENAI_API_KEY")
        self.assertEqual(updated.json()["headers"], {"X-Project": "one"})
        self.assertEqual(null_model.status_code, 400)
        self.assertEqual(default_delete.status_code, 409)
        self.assertTrue(made_default.json()["is_default"])
        self.assertEqual(removed.status_code, 200)
        self.assertEqual(only_delete.status_code, 409)
        self.assertEqual(missing.status_code, 404)
        self.assertEqual(stored.default_profile, "openai-mini")
        self.assertEqual(stored.names(), ["openai-mini"])
        self.assertIsNone(stored.get().api_key)
        self.assertEqual(stored.get().api_key_env, "OPENAI_API_KEY")

    def test_profile_api_validates_configuration_and_lists_models(self) -> None:
        from pyagent.api import create_app

        with tempfile.TemporaryDirectory() as td:
            profile_path = Path(td) / "profiles.json"
            profile_path.write_text(
                json.dumps(
                    {
                        "default_profile": "local",
                        "profiles": {
                            "local": {
                                "provider": "ollama",
                                "model": "qwen",
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ,
                {"PYAGENT_MODEL_PROFILES_PATH": str(profile_path)},
            ):
                client = TestClient(create_app())
                invalid = client.post(
                    "/profiles",
                    json={
                        "name": "bad",
                        "provider": "ollama",
                        "api_mode": "responses",
                        "model": "qwen",
                    },
                )
                fake_model_client = mock.Mock()
                fake_model_client.list_models.return_value = {
                    "models": ["qwen:latest", "qwen:latest", "coder:7b"]
                }
                with mock.patch(
                    "pyagent.llm_client.build_chat_client",
                    return_value=fake_model_client,
                ) as mock_build:
                    models = client.get("/profiles/local/models")
                failed_model_client = mock.Mock()
                failed_model_client.list_models.return_value = {
                    "error": "endpoint unavailable"
                }
                with mock.patch(
                    "pyagent.llm_client.build_chat_client",
                    return_value=failed_model_client,
                ):
                    model_error = client.get("/profiles/local/models")

        self.assertEqual(invalid.status_code, 400)
        self.assertEqual(models.status_code, 200)
        self.assertEqual(
            models.json(),
            {"profile": "local", "models": ["qwen:latest", "coder:7b"]},
        )
        mock_build.assert_called_once()
        fake_model_client.list_models.assert_called_once_with()
        fake_model_client.close.assert_called_once_with()
        self.assertEqual(model_error.status_code, 502)
        self.assertEqual(
            model_error.json(), {"detail": "endpoint unavailable"}
        )
        failed_model_client.close.assert_called_once_with()

    def test_agent_definition_api_crud_and_revision_lookup(self) -> None:
        from pyagent.api import create_app

        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"PYAGENT_USER_DIR": td}):
                client = TestClient(create_app())

                created = client.post(
                    "/agents",
                    json={
                        "name": "reviewer",
                        "description": "Reviews code",
                        "tools": ["read_file"],
                        "labels": {"team": "engineering"},
                    },
                )
                self.assertEqual(created.status_code, 201)
                self.assertEqual(created.json()["revision"], 1)

                updated = client.put(
                    "/agents/reviewer",
                    json={"description": "Reviews Python code"},
                )
                self.assertEqual(updated.status_code, 200)
                self.assertEqual(updated.json()["revision"], 2)

                original = client.get("/agents/reviewer",
                                      params={"revision": 1})
                self.assertEqual(original.status_code, 200)
                self.assertEqual(
                    original.json()["description"], "Reviews code")

                revisions = client.get("/agents/reviewer/revisions")
                self.assertEqual(revisions.status_code, 200)
                self.assertEqual(
                    [item["revision"]
                        for item in revisions.json()["revisions"]],
                    [1, 2],
                )

                listed = client.get("/agents")
                self.assertEqual(listed.status_code, 200)
                self.assertEqual(
                    [item["name"] for item in listed.json()["agents"]],
                    ["reviewer"],
                )

                removed = client.delete("/agents/reviewer")
                self.assertEqual(removed.status_code, 200)
                self.assertEqual(client.get(
                    "/agents/reviewer").status_code, 404)

    def test_agent_definition_run_endpoint_uses_resolved_agent(self) -> None:
        from pyagent.api import create_app

        mock_agent = mock.Mock()
        mock_agent.run.return_value = [
            {"type": "assistant_done", "content": "Reviewed"}
        ]
        mock_agent.current_profile.return_value = SimpleNamespace(
            name="local",
            provider="ollama",
            model="test-model",
            resolved_api_mode=lambda: "chat_completions",
        )
        mock_agent.messages = [{"role": "assistant", "content": "Reviewed"}]
        mock_agent.project_context_files = ["AGENTS.md"]
        definition = SimpleNamespace(name="reviewer", revision=3)

        client = TestClient(create_app())
        with mock.patch(
            "pyagent.agent_definitions.build_agent_from_definition",
            return_value=(mock_agent, definition, mock.Mock()),
        ) as mock_build:
            response = client.post(
                "/agents/reviewer/run",
                json={
                    "message": "Review this",
                    "messages": [{"role": "user", "content": "Earlier"}],
                    "revision": 3,
                    "cwd": "/tmp/project",
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["agent"], "reviewer")
        self.assertEqual(response.json()["revision"], 3)
        self.assertEqual(response.json()["response"], "Reviewed")
        mock_build.assert_called_once_with(
            "reviewer", revision=3, cwd="/tmp/project"
        )
        mock_agent.load_extensions.assert_called_once_with()
        mock_agent.load_messages.assert_called_once_with(
            [{"role": "user", "content": "Earlier"}]
        )
        mock_agent.close.assert_called_once_with(reason="api_request_complete")

    def test_agent_definition_stream_endpoint_includes_definition_metadata(self) -> None:
        from pyagent.api import create_app

        mock_agent = mock.Mock()
        mock_agent.run.return_value = [
            {"type": "content_delta", "delta": "Reviewed"},
            {"type": "assistant_done", "content": "Reviewed"},
        ]
        mock_agent.current_profile.return_value = SimpleNamespace(
            name="local",
            provider="ollama",
            model="test-model",
            resolved_api_mode=lambda: "chat_completions",
        )
        mock_agent.messages = [
            {"role": "assistant", "content": "Reviewed"}
        ]
        mock_agent.project_context_files = ["AGENTS.md"]
        definition = SimpleNamespace(name="reviewer", revision=3)

        client = TestClient(create_app())
        with mock.patch(
            "pyagent.agent_definitions.build_agent_from_definition",
            return_value=(mock_agent, definition, mock.Mock()),
        ) as mock_build:
            response = client.post(
                "/agents/reviewer/run/stream",
                json={
                    "message": "Review this",
                    "messages": [{"role": "user", "content": "Earlier"}],
                    "revision": 3,
                    "cwd": "/tmp/project",
                },
            )

        self.assertEqual(response.status_code, 200)
        events = _decode_sse_events(response.text)
        self.assertEqual(
            [event["type"] for event in events],
            ["start", "content_delta", "done"],
        )
        self.assertEqual(events[0]["agent"], "reviewer")
        self.assertEqual(events[0]["revision"], 3)
        self.assertEqual(events[-1]["agent"], "reviewer")
        self.assertEqual(events[-1]["revision"], 3)
        self.assertEqual(events[-1]["response"], "Reviewed")
        mock_build.assert_called_once_with(
            "reviewer", revision=3, cwd="/tmp/project"
        )
        mock_agent.load_messages.assert_called_once_with(
            [{"role": "user", "content": "Earlier"}]
        )
        mock_agent.load_extensions.assert_called_once_with()
        mock_agent.close.assert_called_once_with(reason="api_request_complete")

    def test_run_stream_forwards_thinking_and_terminal_summary(self) -> None:
        from pyagent.api import create_app

        mock_agent = mock.Mock()
        mock_agent.run.return_value = [
            {"type": "thinking_delta", "delta": "Check "},
            {"type": "thinking_delta", "delta": "first."},
            {"type": "content_delta", "delta": "Done."},
            {
                "type": "assistant_done",
                "content": "Done.",
                "thinking": "Check first.",
            },
        ]
        mock_agent.current_profile.return_value = SimpleNamespace(
            name="p1",
            provider="ollama",
            model="m1",
            resolved_api_mode=lambda: "chat_completions",
        )
        mock_agent.messages = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Done."},
        ]
        mock_agent.project_context_files = []
        mock_agent.log_saved = False

        client = TestClient(create_app())
        with mock.patch(
            "pyagent.main.build_agent_for_request", return_value=mock_agent
        ):
            response = client.post(
                "/run/stream",
                json={"message": "Hi", "profile": "p1", "model": "m1"},
            )

        self.assertEqual(response.status_code, 200)
        events = _decode_sse_events(response.text)
        self.assertEqual(
            [event["type"] for event in events],
            ["start", "thinking_delta", "thinking_delta", "content_delta", "done"],
        )
        self.assertEqual(events[1]["delta"], "Check ")
        self.assertEqual(events[-1]["response"], "Done.")
        self.assertEqual(events[-1]["thinking"], "Check first.")

    def test_run_endpoint_returns_agent_response_payload(self) -> None:
        from pyagent.api import create_app

        mock_agent = mock.Mock()
        mock_agent.run.return_value = [
            {"type": "content_delta", "delta": "Hello "},
            {"type": "assistant_done", "content": "Hello World!"},
        ]
        mock_agent.current_profile.return_value = SimpleNamespace(
            name="p1", provider="ollama", model="m1"
        )
        mock_agent.project_context_files = ["AGENTS.md", "skills/testing.md"]
        mock_agent.messages = [
            {"role": "system", "content": "ctx"},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello World!"},
        ]
        prior_messages = [{"role": "user", "content": "Earlier"}]

        client = TestClient(create_app())
        with mock.patch("pyagent.main.build_agent_for_request", return_value=mock_agent) as mock_build:
            response = client.post(
                "/run",
                json={
                    "message": "Hi",
                    "messages": prior_messages,
                    "profile": "p1",
                    "model": "m1",
                    "cwd": "/tmp",
                    "skills": ["foo.md"],
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "run_id": response.json()["run_id"],
                "parent_run_id": None,
                "log_saved": False,
                "warnings": [],
                "response": "Hello World!",
                "thinking": "",
                "profile": "p1",
                "provider": "ollama",
                "api_mode": "chat_completions",
                "model": "m1",
                "messages": mock_agent.messages,
                "context_files": ["AGENTS.md", "skills/testing.md"],
                "generation": {},
            },
        )
        mock_build.assert_called_once_with(
            profile="p1", model="m1", cwd="/tmp", skills=["foo.md"]
        )
        mock_agent.load_messages.assert_called_once_with(prior_messages)
        mock_agent.run.assert_called_once_with("Hi")

    def test_run_endpoint_rejects_invalid_request_body(self) -> None:
        from pyagent.api import create_app

        client = TestClient(create_app())

        response = client.post("/run", json={"message": ""})

        self.assertEqual(response.status_code, 422)

    def test_run_endpoint_returns_400_for_bad_request_configuration(self) -> None:
        from pyagent.api import create_app

        client = TestClient(create_app())
        with mock.patch(
            "pyagent.main.build_agent_for_request",
            side_effect=ValueError("Unknown skill: nope.md"),
        ):
            response = client.post(
                "/run",
                json={"message": "Hi", "skills": ["nope.md"]},
            )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json(), {"detail": "Unknown skill: nope.md"})

    def test_run_endpoint_returns_400_for_invalid_messages(self) -> None:
        from pyagent.api import create_app

        mock_agent = mock.Mock()
        mock_agent.load_messages.side_effect = ValueError(
            "each message must include a non-empty string role"
        )

        client = TestClient(create_app())
        with mock.patch("pyagent.main.build_agent_for_request", return_value=mock_agent):
            response = client.post(
                "/run",
                json={"message": "Hi", "messages": [{"content": "oops"}]},
            )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.json(),
            {"detail": "each message must include a non-empty string role"},
        )

    def test_run_endpoint_returns_http_error_for_agent_error_event(self) -> None:
        from pyagent.api import create_app

        mock_agent = mock.Mock()
        mock_agent.run.return_value = [
            {"type": "error", "message": "API Error: boom"},
        ]

        client = TestClient(create_app())
        with mock.patch("pyagent.main.build_agent_for_request", return_value=mock_agent):
            response = client.post("/run", json={"message": "Hi"})

        self.assertEqual(response.status_code, 502)
        self.assertEqual(response.json(), {"detail": "API Error: boom"})

    def test_run_stream_endpoint_emits_ordered_events_and_final_metadata(self) -> None:
        from pyagent.api import create_app

        mock_agent = mock.Mock()
        mock_agent.run.return_value = [
            {"type": "debug", "label": "chunk", "data": {"raw": True}},
            {"type": "assistant_start"},
            {"type": "content_delta", "delta": "Hello\n"},
            {
                "type": "tool_call",
                "tool_call_id": "call-1",
                "name": "read_file",
                "arguments": {"path": "README.md"},
            },
            {
                "type": "tool_result",
                "tool_call_id": "call-1",
                "name": "read_file",
                "result": "Contents",
                "is_error": False,
            },
            {"type": "content_delta", "delta": "World!"},
            {"type": "assistant_done", "content": "Hello\nWorld!"},
        ]
        mock_agent.current_profile.return_value = SimpleNamespace(
            name="p1",
            provider="ollama",
            model="m1",
            resolved_api_mode=lambda: "chat_completions",
        )
        mock_agent.project_context_files = ["AGENTS.md"]
        mock_agent.messages = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello\nWorld!"},
        ]
        prior_messages = [{"role": "user", "content": "Earlier"}]

        client = TestClient(create_app())
        with mock.patch(
            "pyagent.main.build_agent_for_request", return_value=mock_agent
        ) as mock_build:
            response = client.post(
                "/run/stream",
                json={
                    "message": "Hi",
                    "messages": prior_messages,
                    "profile": "p1",
                    "model": "m1",
                    "cwd": "/tmp",
                    "skills": ["foo.md"],
                },
            )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(
            response.headers["content-type"].startswith("text/event-stream")
        )
        self.assertEqual(response.headers["cache-control"], "no-cache")
        self.assertEqual(response.headers["x-accel-buffering"], "no")
        events = _decode_sse_events(response.text)
        self.assertEqual(
            [event["type"] for event in events],
            [
                "start",
                "assistant_start",
                "content_delta",
                "tool_call",
                "tool_result",
                "content_delta",
                "done",
            ],
        )
        self.assertEqual(
            [event["sequence"] for event in events],
            list(range(1, len(events) + 1)),
        )
        self.assertEqual({event["run_id"] for event in events}, {
                         events[0]["run_id"]})
        self.assertTrue(all(event["schema_version"] == 1 for event in events))
        self.assertEqual(events[3]["tool_call_id"], "call-1")
        self.assertEqual(events[4]["tool_call_id"], "call-1")
        self.assertFalse(events[4]["is_error"])
        self.assertEqual(events[-1]["response"], "Hello\nWorld!")
        self.assertEqual(events[-1]["messages"], mock_agent.messages)
        self.assertEqual(events[-1]["context_files"], ["AGENTS.md"])
        mock_build.assert_called_once_with(
            profile="p1", model="m1", cwd="/tmp", skills=["foo.md"]
        )
        mock_agent.load_messages.assert_called_once_with(prior_messages)
        mock_agent.load_extensions.assert_called_once_with()
        mock_agent.close.assert_called_once_with(reason="api_request_complete")

    def test_run_stream_supports_debug_and_terminal_error_events(self) -> None:
        from pyagent.api import create_app

        debug_agent = mock.Mock()
        debug_agent.run.return_value = [
            {"type": "debug", "label": "chunk", "data": {"raw": True}},
            {"type": "assistant_done", "content": "Done"},
        ]
        debug_agent.current_profile.return_value = SimpleNamespace(
            name="p1", provider="ollama", model="m1"
        )
        debug_agent.project_context_files = []
        debug_agent.messages = [{"role": "assistant", "content": "Done"}]

        error_agent = mock.Mock()
        error_agent.run.return_value = [
            {"type": "error", "message": "API Error: boom"},
            {"type": "assistant_done", "content": "not reached"},
        ]
        error_agent.current_profile.return_value = SimpleNamespace(
            name="p1", provider="ollama", model="m1"
        )
        error_agent.project_context_files = []
        error_agent.messages = []

        client = TestClient(create_app())
        with mock.patch(
            "pyagent.main.build_agent_for_request",
            side_effect=[debug_agent, error_agent],
        ):
            debug_response = client.post(
                "/run/stream?include_debug=true", json={"message": "Hi"}
            )
            error_response = client.post(
                "/run/stream", json={"message": "Hi"}
            )

        debug_events = _decode_sse_events(debug_response.text)
        self.assertEqual(
            [event["type"] for event in debug_events],
            ["start", "debug", "done"],
        )
        error_events = _decode_sse_events(error_response.text)
        self.assertEqual(
            [event["type"] for event in error_events], ["start", "error"]
        )
        self.assertEqual(error_events[-1]["code"], "agent_error")
        self.assertEqual(error_events[-1]["message"], "API Error: boom")
        debug_agent.close.assert_called_once_with(
            reason="api_request_complete")
        error_agent.close.assert_called_once_with(
            reason="api_request_complete")

    def test_run_stream_normalizes_incomplete_and_internal_failures(self) -> None:
        from pyagent.api import create_app

        def broken_events():
            yield {"type": "content_delta", "delta": "Partial"}
            raise RuntimeError("stream exploded")

        incomplete_agent = mock.Mock()
        incomplete_agent.run.return_value = []
        incomplete_agent.current_profile.return_value = SimpleNamespace(
            name="p1", provider="ollama", model="m1"
        )
        incomplete_agent.project_context_files = []
        incomplete_agent.messages = []

        broken_agent = mock.Mock()
        broken_agent.run.return_value = broken_events()
        broken_agent.current_profile.return_value = SimpleNamespace(
            name="p1", provider="ollama", model="m1"
        )
        broken_agent.project_context_files = []
        broken_agent.messages = []

        client = TestClient(create_app())
        with mock.patch(
            "pyagent.main.build_agent_for_request",
            side_effect=[incomplete_agent, broken_agent],
        ):
            incomplete_response = client.post(
                "/run/stream", json={"message": "Hi"}
            )
            broken_response = client.post(
                "/run/stream", json={"message": "Hi"}
            )

        incomplete_events = _decode_sse_events(incomplete_response.text)
        self.assertEqual(
            [event["type"] for event in incomplete_events],
            ["start", "error"],
        )
        self.assertEqual(incomplete_events[-1]["code"], "incomplete_run")
        broken_events_response = _decode_sse_events(broken_response.text)
        self.assertEqual(
            [event["type"] for event in broken_events_response],
            ["start", "content_delta", "error"],
        )
        self.assertEqual(
            broken_events_response[-1]["code"], "internal_error"
        )
        self.assertEqual(
            broken_events_response[-1]["message"], "stream exploded"
        )
        incomplete_agent.close.assert_called_once_with(
            reason="api_request_complete"
        )
        broken_agent.close.assert_called_once_with(
            reason="api_request_complete"
        )

    def test_run_stream_returns_configuration_errors_before_streaming(self) -> None:
        from pyagent.api import create_app

        client = TestClient(create_app())
        with mock.patch(
            "pyagent.main.build_agent_for_request",
            side_effect=ValueError("Unknown profile 'missing'"),
        ):
            response = client.post(
                "/run/stream", json={"message": "Hi", "profile": "missing"}
            )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(
            response.json(), {"detail": "Unknown profile 'missing'"}
        )

    def test_prompt_api_manages_uploaded_prompts(self) -> None:
        from pyagent.api import create_app

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            user_dir = base / "user"
            active_prompt = base / "active" / "system_prompt.txt"
            env = {
                "PYAGENT_USER_DIR": str(user_dir),
                "PYAGENT_SYSTEM_PROMPT_PATH": str(active_prompt),
            }
            with mock.patch.dict(os.environ, env):
                client = TestClient(create_app())

                installed = client.post(
                    "/prompts/install",
                    files={
                        "file": ("coder.md", b"Coder prompt", "text/markdown")},
                )
                self.assertEqual(installed.status_code, 200)
                self.assertEqual(installed.json()["label"], "coder.md")

                listed = client.get("/prompts")
                self.assertEqual(listed.status_code, 200)
                self.assertEqual(
                    [item["label"] for item in listed.json()["items"]],
                    ["coder.md"],
                )

                shown = client.get("/prompts/coder.md")
                self.assertEqual(shown.status_code, 200)
                self.assertEqual(shown.json()["content"], "Coder prompt")

                used = client.post("/prompts/coder.md/use")
                self.assertEqual(used.status_code, 200)
                self.assertEqual(active_prompt.read_text(
                    encoding="utf-8"), "Coder prompt")

                removed = client.delete("/prompts/coder.md")
                self.assertEqual(removed.status_code, 200)
                self.assertFalse(
                    (user_dir / "system_prompts" / "coder.md").exists())

    def test_skill_api_installs_from_url_lists_and_removes(self) -> None:
        from pyagent.api import create_app

        class FakeUrlResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            @staticmethod
            def read() -> bytes:
                return b"---\nname: review\ndescription: Review code.\n---\n\nUse care.\n"

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            user_dir = base / "user"
            project = base / "project"
            (project / "skills" / "testing").mkdir(parents=True)
            (project / "skills" / "testing" / "SKILL.md").write_text(
                "---\nname: testing\ndescription: Testing guidance.\n---\n\nPrefer unit tests.\n",
                encoding="utf-8"
            )
            with mock.patch.dict(os.environ, {"PYAGENT_USER_DIR": str(user_dir)}):
                client = TestClient(create_app())
                with mock.patch("pyagent.resources.request.urlopen", return_value=FakeUrlResponse()):
                    installed = client.post(
                        "/skills/install",
                        json={"url": "https://example.test/review.md"},
                    )
                self.assertEqual(installed.status_code, 200)
                self.assertEqual(installed.json()["label"], "review")

                listed = client.get("/skills", params={"cwd": str(project)})
                self.assertEqual(listed.status_code, 200)
                skill_ids = {item["id"] for item in listed.json()["skills"]}
                self.assertIn("user:review", skill_ids)
                self.assertIn("project:testing", skill_ids)

                removed = client.delete("/skills/review")
                self.assertEqual(removed.status_code, 200)
                self.assertFalse((user_dir / "skills" / "review").exists())

    def test_tool_api_lists_and_manages_tool_files(self) -> None:
        from pyagent.api import create_app

        with tempfile.TemporaryDirectory() as td:
            user_dir = Path(td) / "user"
            env = {
                "PYAGENT_USER_DIR": str(user_dir),
                "PYAGENT_BUILTIN_TOOLS_ENABLED": "true",
                "PYAGENT_USER_TOOLS_ENABLED": "true",
            }
            with mock.patch.dict(os.environ, env):
                client = TestClient(create_app())

                listed = client.get("/tools")
                self.assertEqual(listed.status_code, 200)
                builtin_names = {item["name"]
                                 for item in listed.json()["builtin"]}
                self.assertIn("read_file", builtin_names)

                created = client.post("/tools/new", json={"name": "demo_tool"})
                self.assertEqual(created.status_code, 200)
                self.assertTrue(
                    (user_dir / "tools" / "demo_tool.py").is_file())

                located = client.get("/tools/demo_tool/path")
                self.assertEqual(located.status_code, 200)
                self.assertEqual(
                    Path(located.json()["path"]).name, "demo_tool.py")

                disabled = client.post("/tools/demo_tool/disable")
                self.assertEqual(disabled.status_code, 200)
                self.assertTrue(
                    (user_dir / "tools" / "disabled" / "demo_tool.py").is_file())

                enabled = client.post("/tools/demo_tool/enable")
                self.assertEqual(enabled.status_code, 200)
                self.assertTrue(
                    (user_dir / "tools" / "demo_tool.py").is_file())

                removed = client.delete("/tools/demo_tool.py")
                self.assertEqual(removed.status_code, 200)
                self.assertFalse(
                    (user_dir / "tools" / "demo_tool.py").exists())

    def test_extension_api_manages_disk_lifecycle(self) -> None:
        from pyagent.api import create_app

        with tempfile.TemporaryDirectory() as td:
            user_dir = Path(td) / "user"
            with mock.patch.dict(os.environ, {"PYAGENT_USER_DIR": str(user_dir)}):
                client = TestClient(create_app())

                created = client.post("/extensions/new", json={"name": "demo"})
                self.assertEqual(created.status_code, 200)
                self.assertTrue((user_dir / "extensions" /
                                "demo" / "__init__.py").is_file())

                listed = client.get("/extensions")
                self.assertEqual(listed.status_code, 200)
                self.assertEqual(
                    [item["name"] for item in listed.json()["enabled"]],
                    ["demo"],
                )

                disabled = client.post("/extensions/demo/disable")
                self.assertEqual(disabled.status_code, 200)
                self.assertTrue((user_dir / "extensions" /
                                "disabled" / "demo").is_dir())

                enabled = client.post("/extensions/demo/enable")
                self.assertEqual(enabled.status_code, 200)
                self.assertTrue((user_dir / "extensions" / "demo").is_dir())

                removed = client.delete("/extensions/demo")
                self.assertEqual(removed.status_code, 200)
                self.assertFalse((user_dir / "extensions" / "demo").exists())

    def test_extension_api_installs_python_files_and_zip_packages(self) -> None:
        from pyagent.api import create_app

        with tempfile.TemporaryDirectory() as td:
            user_dir = Path(td) / "user"
            with mock.patch.dict(os.environ, {"PYAGENT_USER_DIR": str(user_dir)}):
                client = TestClient(create_app())

                single = client.post(
                    "/extensions/install",
                    files={
                        "file": (
                            "guard.py",
                            b"def register(bus, name):\n    pass\n",
                            "text/x-python",
                        )
                    },
                )
                self.assertEqual(single.status_code, 200)
                self.assertTrue(
                    (user_dir / "extensions" / "guard.py").is_file()
                )

                archive_bytes = io.BytesIO()
                with zipfile.ZipFile(archive_bytes, "w") as archive:
                    archive.writestr(
                        "source-package/__init__.py",
                        "def register(bus, name):\n    pass\n",
                    )
                    archive.writestr(
                        "source-package/skills/review.md", "# Review\n"
                    )
                package = client.post(
                    "/extensions/install",
                    data={"name": "review_pack"},
                    files={
                        "file": (
                            "source-package.zip",
                            archive_bytes.getvalue(),
                            "application/zip",
                        )
                    },
                )
                self.assertEqual(package.status_code, 200)
                self.assertTrue(
                    (user_dir / "extensions" /
                     "review_pack" / "__init__.py").is_file()
                )
                self.assertTrue(
                    (
                        user_dir
                        / "extensions"
                        / "review_pack"
                        / "skills"
                        / "review.md"
                    ).is_file()
                )

                listed = client.get("/extensions").json()
                self.assertEqual(
                    [item["name"] for item in listed["enabled"]],
                    ["guard", "review_pack"],
                )

    def test_extension_zip_install_rejects_path_traversal(self) -> None:
        from pyagent.api import create_app

        archive_bytes = io.BytesIO()
        with zipfile.ZipFile(archive_bytes, "w") as archive:
            archive.writestr("package/__init__.py", "")
            archive.writestr("package/../../escaped.py", "bad")

        with tempfile.TemporaryDirectory() as td:
            user_dir = Path(td) / "user"
            with mock.patch.dict(os.environ, {"PYAGENT_USER_DIR": str(user_dir)}):
                response = TestClient(create_app()).post(
                    "/extensions/install",
                    data={"name": "unsafe"},
                    files={
                        "file": (
                            "unsafe.zip",
                            archive_bytes.getvalue(),
                            "application/zip",
                        )
                    },
                )

            self.assertEqual(response.status_code, 400)
            self.assertIn("Unsafe path", response.json()["detail"])
            self.assertFalse((Path(td) / "escaped.py").exists())


class PyAgentClientTests(unittest.TestCase):
    def test_run_includes_messages_payload(self) -> None:
        from pyagent.client import PyAgentClient

        client = PyAgentClient()
        response_payload = {
            "response": "Hello World!",
            "profile": "p1",
            "provider": "ollama",
            "model": "m1",
            "messages": [{"role": "assistant", "content": "Hello World!"}],
            "context_files": ["AGENTS.md"],
        }

        with mock.patch.object(client, "_request_json", return_value=response_payload) as mock_request:
            result = client.run(
                "Hi",
                messages=[{"role": "user", "content": "Earlier"}],
                profile="p1",
                model="m1",
                cwd="/tmp",
                skills=["foo.md"],
            )

        self.assertEqual(result.response, "Hello World!")
        mock_request.assert_called_once_with(
            "POST",
            "/run",
            {
                "message": "Hi",
                "messages": [{"role": "user", "content": "Earlier"}],
                "profile": "p1",
                "model": "m1",
                "cwd": "/tmp",
                "skills": ["foo.md"],
            },
        )

    def test_stream_helpers_build_expected_paths_and_payloads(self) -> None:
        from pyagent.client import PyAgentClient

        client = PyAgentClient()
        stream = iter([{"type": "done"}])
        with mock.patch.object(
            client, "_stream_sse", return_value=stream
        ) as mock_stream:
            result = client.stream_run(
                "Hi",
                messages=[{"role": "user", "content": "Earlier"}],
                profile="p1",
                model="m1",
                cwd="/tmp",
                skills=["foo.md"],
                include_debug=True,
            )
        self.assertIs(result, stream)
        mock_stream.assert_called_once_with(
            "POST",
            "/run/stream?include_debug=true",
            {
                "message": "Hi",
                "messages": [{"role": "user", "content": "Earlier"}],
                "profile": "p1",
                "model": "m1",
                "cwd": "/tmp",
                "skills": ["foo.md"],
            },
        )

        agent_stream = iter([{"type": "done"}])
        with mock.patch.object(
            client, "_stream_sse", return_value=agent_stream
        ) as mock_stream:
            result = client.stream_agent(
                "review agent",
                "Review",
                revision=2,
                cwd="/tmp/project",
            )
        self.assertIs(result, agent_stream)
        mock_stream.assert_called_once_with(
            "POST",
            "/agents/review%20agent/run/stream",
            {
                "message": "Review",
                "messages": [],
                "revision": 2,
                "cwd": "/tmp/project",
            },
        )

    def test_management_helpers_call_expected_endpoints(self) -> None:
        from pyagent.client import PyAgentClient

        client = PyAgentClient()
        with mock.patch.object(client, "_request_json", return_value={"version": "1.2.3"}) as mock_request:
            self.assertEqual(client.version(), {"version": "1.2.3"})
        mock_request.assert_called_once_with("GET", "/version")

        with mock.patch.object(client, "_request_json", return_value={"message": "ok"}) as mock_request:
            result = client.new_extension(
                "demo", url="https://example.test/repo.git")
        self.assertEqual(result, {"message": "ok"})
        mock_request.assert_called_once_with(
            "POST",
            "/extensions/new",
            {"name": "demo", "url": "https://example.test/repo.git"},
        )

    def test_profile_helpers_call_expected_endpoints(self) -> None:
        from pyagent.client import PyAgentClient

        client = PyAgentClient()
        cases = [
            ("list_profiles", (), {}, "GET", "/profiles", None),
            (
                "show_profile",
                ("openai mini",),
                {},
                "GET",
                "/profiles/openai%20mini",
                None,
            ),
            (
                "create_profile",
                ({"name": "remote", "provider": "openai", "model": "gpt"},),
                {},
                "POST",
                "/profiles",
                {"name": "remote", "provider": "openai", "model": "gpt"},
            ),
            (
                "update_profile",
                ("remote", {"model": "gpt-new"}),
                {},
                "PUT",
                "/profiles/remote",
                {"model": "gpt-new"},
            ),
            (
                "set_default_profile",
                ("remote",),
                {},
                "POST",
                "/profiles/remote/default",
                {},
            ),
            (
                "remove_profile",
                ("remote",),
                {},
                "DELETE",
                "/profiles/remote",
                None,
            ),
            (
                "list_profile_models",
                ("remote",),
                {},
                "GET",
                "/profiles/remote/models",
                None,
            ),
        ]
        for method_name, args, kwargs, http_method, path, payload in cases:
            with self.subTest(method=method_name), mock.patch.object(
                client, "_request_json", return_value={"ok": True}
            ) as mock_request:
                result = getattr(client, method_name)(*args, **kwargs)
            self.assertEqual(result, {"ok": True})
            if payload is None:
                mock_request.assert_called_once_with(http_method, path)
            else:
                mock_request.assert_called_once_with(
                    http_method, path, payload)

    def test_agent_definition_helpers_call_expected_endpoints(self) -> None:
        from pyagent.client import PyAgentClient

        client = PyAgentClient()
        with mock.patch.object(
            client, "_request_json", return_value={"name": "reviewer"}
        ) as mock_request:
            result = client.create_agent(
                {"name": "reviewer", "tools": ["read_file"]}
            )
        self.assertEqual(result, {"name": "reviewer"})
        mock_request.assert_called_once_with(
            "POST", "/agents", {"name": "reviewer", "tools": ["read_file"]}
        )

        run_payload = {
            "agent": "reviewer",
            "revision": 2,
            "response": "Done",
            "profile": "local",
            "provider": "ollama",
            "api_mode": "chat_completions",
            "model": "test-model",
            "messages": [{"role": "assistant", "content": "Done"}],
            "context_files": [],
        }
        with mock.patch.object(
            client, "_request_json", return_value=run_payload
        ) as mock_request:
            result = client.run_agent(
                "reviewer",
                "Review",
                revision=2,
                cwd="/tmp/project",
            )
        self.assertEqual(result.agent, "reviewer")
        self.assertEqual(result.revision, 2)
        self.assertEqual(result.response, "Done")
        mock_request.assert_called_once_with(
            "POST",
            "/agents/reviewer/run",
            {
                "message": "Review",
                "messages": [],
                "revision": 2,
                "cwd": "/tmp/project",
            },
        )

    def test_install_helper_supports_url_and_file_uploads(self) -> None:
        from pyagent.client import PyAgentClient

        client = PyAgentClient()
        with mock.patch.object(client, "_request_json", return_value={"label": "coder.md"}) as mock_request:
            self.assertEqual(
                client.install_prompt(
                    url="https://example.test/coder.md", force=True),
                {"label": "coder.md"},
            )
        mock_request.assert_called_once_with(
            "POST",
            "/prompts/install",
            {"url": "https://example.test/coder.md", "force": True},
        )

        with tempfile.NamedTemporaryFile(suffix=".py") as tmp:
            tmp.write(b"print('hi')\n")
            tmp.flush()
            with mock.patch.object(client, "_request_multipart", return_value={"label": "tool.py"}) as mock_upload:
                self.assertEqual(
                    client.install_tool(file_path=tmp.name, name="tool.py"),
                    {"label": "tool.py"},
                )
        mock_upload.assert_called_once()

        with mock.patch.object(
            client,
            "_request_json",
            return_value={"message": "installed"},
        ) as mock_extension_request:
            self.assertEqual(
                client.install_extension(
                    url="https://example.test/guard.zip",
                    name="guard",
                ),
                {"message": "installed"},
            )
        mock_extension_request.assert_called_once_with(
            "POST",
            "/extensions/install",
            {
                "url": "https://example.test/guard.zip",
                "force": False,
                "name": "guard",
            },
        )


class AgentMessageLoadingTests(unittest.TestCase):
    def test_load_messages_ignores_system_messages_and_preserves_current_system(self) -> None:
        agent = Agent()
        original_system = agent.messages[0]["content"]

        agent.load_messages(
            [
                {"role": "system", "content": "ignore me"},
                {"role": "user", "content": "Earlier"},
                {"role": "assistant", "content": "Sure"},
            ]
        )

        self.assertEqual(agent.messages[0]["role"], "system")
        self.assertEqual(agent.messages[0]["content"], original_system)
        self.assertEqual(
            agent.messages[1:],
            [
                {"role": "user", "content": "Earlier"},
                {"role": "assistant", "content": "Sure"},
            ],
        )

    def test_load_messages_preserves_tool_metadata(self) -> None:
        agent = Agent()

        agent.load_messages(
            [
                {
                    "role": "assistant",
                    "content": "Running tool",
                    "tool_calls": [{"id": "call-1", "type": "function"}],
                },
                {
                    "role": "tool",
                    "content": "done",
                    "tool_call_id": "call-1",
                    "name": "list_files",
                },
            ]
        )

        self.assertEqual(agent.messages[1]["tool_calls"], [
                         {"id": "call-1", "type": "function"}])
        self.assertEqual(agent.messages[2]["tool_call_id"], "call-1")
        self.assertEqual(agent.messages[2]["name"], "list_files")

    def test_load_messages_rejects_invalid_role(self) -> None:
        agent = Agent()

        with self.assertRaisesRegex(ValueError, "non-empty string role"):
            agent.load_messages([{"content": "oops"}])


class MainCliTests(unittest.TestCase):
    def test_single_shot_mode_prints_response_and_exits(self) -> None:
        # Mock the Agent to avoid real LLM calls
        with mock.patch("pyagent.main.Agent") as MockAgent, mock.patch("pyagent.main.load_full_context", return_value=("ctx", [])):
            mock_agent_instance = MockAgent.return_value
            # Simulate the generator returned by agent.run()
            mock_agent_instance.run.return_value = [
                {"type": "content_delta", "delta": "Hello "},
                {"type": "content_delta", "delta": "World!"},
                {"type": "assistant_done", "content": "Hello World!"},
            ]

            # Mock sys.argv to simulate: pyagent --prompt "Hi"
            with mock.patch("sys.argv", ["pyagent", "--prompt", "Hi"]):
                with mock.patch("sys.stdout") as mock_stdout:
                    # We expect sys.exit(0) to be called
                    with self.assertRaises(SystemExit) as cm:
                        main_entry()

                    self.assertEqual(cm.exception.code, 0)
                    # The current implementation in main.py only prints the final content
                    # from the assistant_done event.
                    mock_stdout.write.assert_called_with("Hello World!")

    def test_single_shot_mode_passes_profile_model_and_loaded_context(self) -> None:
        context_sources = [SimpleNamespace(label="~/.pyagent/AGENTS.md")]
        with mock.patch("pyagent.main.Agent") as MockAgent, mock.patch(
            "pyagent.main.load_full_context",
            return_value=("ctx", context_sources),
        ) as mock_load_context:
            mock_agent_instance = MockAgent.return_value
            mock_agent_instance.run.return_value = [
                {"type": "assistant_done", "content": "Done"}
            ]

            # Simulate: pyagent --profile my-profile --model my-model --prompt "Hi"
            with mock.patch("sys.argv", ["pyagent", "--profile", "my-profile", "--model", "my-model", "--prompt", "Hi"]):
                with mock.patch("sys.stdout"):
                    with self.assertRaises(SystemExit):
                        main_entry()

                    mock_load_context.assert_called_once()
                    # Verify Agent was instantiated with the correct overrides
                    MockAgent.assert_called_once_with(
                        profile="my-profile",
                        model="my-model",
                        project_context="ctx",
                        project_context_files=["~/.pyagent/AGENTS.md"],
                        workspace=os.getcwd(),
                    )

    def test_single_shot_mode_loads_requested_skills(self) -> None:
        context_sources = [SimpleNamespace(label="~/.pyagent/skills/foo.md")]
        with mock.patch("pyagent.main.Agent") as MockAgent, mock.patch(
            "pyagent.main.resolve_available_skill",
            side_effect=[SimpleNamespace(id="user:foo.md"), SimpleNamespace(
                id="user:folder/bar.skill")],
        ) as mock_resolve_skill, mock.patch(
            "pyagent.main.load_full_context",
            return_value=("ctx", context_sources),
        ) as mock_load_context:
            mock_agent_instance = MockAgent.return_value
            mock_agent_instance.run.return_value = [
                {"type": "assistant_done", "content": "Done"}
            ]

            with mock.patch(
                "sys.argv",
                ["pyagent", "--skills", "foo.md,folder/bar.skill", "--prompt", "Hi"],
            ):
                with mock.patch("sys.stdout"):
                    with self.assertRaises(SystemExit) as cm:
                        main_entry()

            self.assertEqual(cm.exception.code, 0)
            self.assertEqual(mock_resolve_skill.call_count, 2)
            mock_load_context.assert_called_once_with(
                mock.ANY,
                loaded_user_skills=["user:foo.md", "user:folder/bar.skill"],
            )

    def test_single_shot_mode_rejects_unknown_skills(self) -> None:
        with mock.patch("pyagent.main.resolve_available_skill", return_value=None), mock.patch("sys.argv", ["pyagent", "--skills", "missing.md", "--prompt", "Hi"]):
            with mock.patch("sys.stderr") as mock_stderr:
                with self.assertRaises(SystemExit) as cm:
                    main_entry()

        self.assertEqual(cm.exception.code, 2)
        mock_stderr.write.assert_any_call(
            "Unknown skill(s): missing.md\nSkills must be specified as scoped IDs (user:<name> or project:<name>) or as bare skill names (project skills take precedence).\n"
        )

    def test_skills_flag_without_prompt_exits_with_error(self) -> None:
        with mock.patch("sys.argv", ["pyagent", "--skills", "foo.md"]):
            with mock.patch("sys.stderr") as mock_stderr:
                with self.assertRaises(SystemExit) as cm:
                    main_entry()

        self.assertEqual(cm.exception.code, 2)
        mock_stderr.write.assert_called_with(
            "--skills is currently supported only with --prompt\n"
        )

    def test_interactive_mode_launches_app(self) -> None:
        fake_ui_module = SimpleNamespace(PyAgentApp=mock.Mock())
        mock_app_instance = fake_ui_module.PyAgentApp.return_value

        with mock.patch.dict(sys.modules, {"pyagent.ui": fake_ui_module}, clear=False):
            with mock.patch("sys.argv", ["pyagent"]):
                with self.assertRaises(SystemExit) as cm:
                    main_entry()

        self.assertEqual(cm.exception.code, 0)
        fake_ui_module.PyAgentApp.assert_called_once()
        mock_app_instance.run.assert_called_once()
        mock_app_instance.agent.close.assert_called_once_with(
            reason="tui_exit")

    def test_agent_chat_launches_tui_with_pinned_definition(self) -> None:
        fake_agent = mock.Mock()
        definition = SimpleNamespace(name="reviewer", revision=3)
        validation = SimpleNamespace(resolved={"skills": []}, warnings=())
        fake_ui_module = SimpleNamespace(PyAgentApp=mock.Mock())
        mock_app = fake_ui_module.PyAgentApp.return_value
        mock_app.agent = fake_agent

        with mock.patch(
            "pyagent.agent_definitions.build_agent_from_definition",
            return_value=(fake_agent, definition, validation),
        ) as mock_build, mock.patch.dict(
            sys.modules, {"pyagent.ui": fake_ui_module}, clear=False
        ):
            with self.assertRaises(SystemExit) as cm:
                main_entry(
                    [
                        "agents",
                        "chat",
                        "reviewer",
                        "--revision",
                        "3",
                        "--cwd",
                        "/tmp/project",
                    ]
                )

        self.assertEqual(cm.exception.code, 0)
        mock_build.assert_called_once_with(
            "reviewer", revision=3, cwd="/tmp/project"
        )
        fake_ui_module.PyAgentApp.assert_called_once_with(
            agent=fake_agent,
            agent_definition=definition,
            agent_validation=validation,
        )
        mock_app.run.assert_called_once_with()
        fake_agent.close.assert_called_once_with(reason="tui_exit")

    def test_agent_chat_reports_invalid_definition_before_opening_tui(self) -> None:
        from pyagent.agent_definitions import AgentDefinitionError

        with mock.patch(
            "pyagent.agent_definitions.build_agent_from_definition",
            side_effect=AgentDefinitionError("Agent definition is invalid"),
        ), mock.patch("sys.stderr") as mock_stderr:
            with self.assertRaises(SystemExit) as cm:
                main_entry(["agents", "chat", "reviewer"])

        self.assertEqual(cm.exception.code, 2)
        mock_stderr.write.assert_called_with("Agent definition is invalid\n")

    def test_run_single_shot_builds_agent_and_returns_final_content(self) -> None:
        mock_agent = mock.Mock()
        mock_agent.run.return_value = [
            {"type": "content_delta", "delta": "Hello "},
            {"type": "assistant_done", "content": "Hello World!"},
        ]
        with mock.patch("pyagent.main.build_agent_for_request", return_value=mock_agent) as mock_build:
            response = run_single_shot(
                prompt="Hi", profile="p1", model="m1", skills=["foo.md"])

        self.assertEqual(response, "Hello World!")
        mock_build.assert_called_once_with(
            profile="p1", model="m1", skills=["foo.md"])

    def test_build_agent_for_request_loads_context_and_passes_labels(self) -> None:
        context_sources = [SimpleNamespace(label="~/.pyagent/AGENTS.md")]
        with mock.patch("pyagent.main.resolve_available_skill", return_value=SimpleNamespace(id="user:foo.md")), mock.patch(
            "pyagent.main.load_full_context",
            return_value=("ctx", context_sources),
        ) as mock_load_context, mock.patch("pyagent.main.Agent") as MockAgent:
            build_agent_for_request(
                profile="prof", model="mod", cwd="/tmp", skills=["foo.md"])

        mock_load_context.assert_called_once_with(
            "/tmp", loaded_user_skills=["user:foo.md"])
        MockAgent.assert_called_once_with(
            profile="prof",
            model="mod",
            project_context="ctx",
            project_context_files=["~/.pyagent/AGENTS.md"],
            workspace="/tmp",
        )

    def test_serve_subcommand_runs_uvicorn(self) -> None:
        fake_uvicorn = SimpleNamespace(run=mock.Mock())
        fake_api_module = SimpleNamespace(
            create_app=mock.Mock(return_value="app-instance"))
        with mock.patch.dict(sys.modules, {"uvicorn": fake_uvicorn, "pyagent.api": fake_api_module}, clear=False):
            with self.assertRaises(SystemExit) as cm:
                main_entry(["serve", "--host", "0.0.0.0", "--port", "9000"])
            self.assertEqual(cm.exception.code, 0)

        fake_api_module.create_app.assert_called_once_with()
        fake_uvicorn.run.assert_called_once_with(
            "app-instance", host="0.0.0.0", port=9000)

    def test_serve_subcommand_exits_when_dependencies_missing(self) -> None:
        real_import = __import__

        def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "uvicorn":
                raise ImportError("No module named 'uvicorn'")
            return real_import(name, globals, locals, fromlist, level)

        with mock.patch("builtins.__import__", side_effect=fake_import), mock.patch("sys.stderr") as mock_stderr:
            with self.assertRaises(SystemExit) as cm:
                main_entry(["serve"])

        self.assertEqual(cm.exception.code, 2)
        mock_stderr.write.assert_called()

    def test_web_subcommand_runs_textual_serve_server(self) -> None:
        fake_server_instance = mock.Mock()
        fake_server_class = mock.Mock(return_value=fake_server_instance)
        fake_textual_serve_module = SimpleNamespace(Server=fake_server_class)

        with mock.patch.dict(
            sys.modules,
            {"textual_serve.server": fake_textual_serve_module},
            clear=False,
        ):
            with self.assertRaises(SystemExit) as cm:
                main_entry(
                    [
                        "web",
                        "--host",
                        "0.0.0.0",
                        "--port",
                        "9001",
                        "--profile",
                        "local-qwen",
                        "--model",
                        "qwen2.5-coder:7b",
                    ]
                )
            self.assertEqual(cm.exception.code, 0)

        fake_server_class.assert_called_once_with(
            command="python -m pyagent --profile local-qwen --model qwen2.5-coder:7b",
            host="0.0.0.0",
            port=9001,
            title="PyAgent",
        )
        fake_server_instance.serve.assert_called_once_with()

    def test_web_subcommand_exits_when_dependencies_missing(self) -> None:
        real_import = __import__

        def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "textual_serve.server":
                raise ImportError("No module named 'textual_serve'")
            return real_import(name, globals, locals, fromlist, level)

        with mock.patch("builtins.__import__", side_effect=fake_import), mock.patch("sys.stderr") as mock_stderr:
            with self.assertRaises(SystemExit) as cm:
                main_entry(["web"])

        self.assertEqual(cm.exception.code, 2)
        mock_stderr.write.assert_called()

    def test_profiles_create_supports_api_mode_and_default_base_url(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            profile_path = Path(temp_dir) / "profiles.json"
            with mock.patch.dict(
                os.environ,
                {"PYAGENT_MODEL_PROFILES_PATH": str(profile_path)},
            ):
                with mock.patch("sys.stdout"):
                    with self.assertRaises(SystemExit) as cm:
                        main_entry(
                            [
                                "profiles",
                                "create",
                                "--name",
                                "responses",
                                "--provider",
                                "openai",
                                "--model",
                                "gpt-4.1-mini",
                                "--api-mode",
                                "responses",
                                "--api-key-env",
                                "OPENAI_API_KEY",
                            ]
                        )
                store = load_profile_store(str(profile_path))

        self.assertEqual(cm.exception.code, 0)
        profile = store.get("responses")
        self.assertEqual(profile.api_mode, "responses")
        self.assertEqual(profile.base_url, "https://api.openai.com/v1")

    def test_agents_subcommands_manage_versioned_definitions(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with mock.patch.dict(os.environ, {"PYAGENT_USER_DIR": temp_dir}):
                with mock.patch("sys.stdout"):
                    with self.assertRaises(SystemExit) as cm:
                        main_entry(
                            [
                                "agents",
                                "create",
                                "reviewer",
                                "--description",
                                "Reviews code",
                                "--tool",
                                "read_file",
                                "--label",
                                "team=engineering",
                            ]
                        )
                    self.assertEqual(cm.exception.code, 0)
                    with self.assertRaises(SystemExit) as cm:
                        main_entry(
                            [
                                "agents",
                                "update",
                                "reviewer",
                                "--description",
                                "Reviews Python code",
                            ]
                        )
                    self.assertEqual(cm.exception.code, 0)

                with mock.patch("sys.stdout") as mock_stdout:
                    with self.assertRaises(SystemExit) as cm:
                        main_entry(
                            ["agents", "show", "reviewer", "--revision", "1"])
                    self.assertEqual(cm.exception.code, 0)
                shown = "".join(
                    str(call.args[0]) for call in mock_stdout.write.call_args_list
                )
                self.assertIn('"revision": 1', shown)
                self.assertIn("Reviews code", shown)

                with mock.patch("sys.stdout") as mock_stdout:
                    with self.assertRaises(SystemExit) as cm:
                        main_entry(["agents", "list"])
                    self.assertEqual(cm.exception.code, 0)
                listed = "".join(
                    str(call.args[0]) for call in mock_stdout.write.call_args_list
                )
                self.assertIn("reviewer", listed)
                self.assertIn("2", listed)

                with mock.patch("sys.stdout"):
                    with self.assertRaises(SystemExit) as cm:
                        main_entry(["agents", "remove", "reviewer"])
                    self.assertEqual(cm.exception.code, 0)
                self.assertFalse(
                    (Path(temp_dir) / "agents" / "reviewer.json").exists()
                )

    def test_prompts_subcommands_manage_system_prompt_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            user_dir = base / "user"
            active_prompt = base / "active" / "system_prompt.txt"
            source = base / "coder.md"
            source.write_text(
                "Coder prompt\nUse concise answers.", encoding="utf-8")

            env = {
                "PYAGENT_USER_DIR": str(user_dir),
                "PYAGENT_SYSTEM_PROMPT_PATH": str(active_prompt),
            }
            with mock.patch.dict(os.environ, env):
                with mock.patch("sys.stdout"):
                    with self.assertRaises(SystemExit) as cm:
                        main_entry(["prompts", "install", str(source)])
                    self.assertEqual(cm.exception.code, 0)

                installed = user_dir / "system_prompts" / "coder.md"
                self.assertTrue(installed.is_file())

                with mock.patch("sys.stdout") as mock_stdout:
                    with self.assertRaises(SystemExit) as cm:
                        main_entry(["prompts", "list"])
                    self.assertEqual(cm.exception.code, 0)
                listed = "".join(
                    call.args[0] for call in mock_stdout.write.call_args_list
                )
                self.assertIn("Prompts in", listed)
                self.assertIn("- coder.md", listed)

                with mock.patch("sys.stdout") as mock_stdout:
                    with self.assertRaises(SystemExit) as cm:
                        main_entry(["prompts", "show", "coder"])
                    self.assertEqual(cm.exception.code, 0)
                written = "".join(
                    call.args[0] for call in mock_stdout.write.call_args_list
                )
                self.assertEqual(
                    written, "Coder prompt\nUse concise answers.\n")

                with mock.patch("sys.stdout"):
                    with self.assertRaises(SystemExit) as cm:
                        main_entry(["prompts", "use", "coder"])
                    self.assertEqual(cm.exception.code, 0)
                self.assertTrue(installed.is_file())
                self.assertEqual(
                    active_prompt.read_text(encoding="utf-8"),
                    "Coder prompt\nUse concise answers.",
                )

                with mock.patch("sys.stdout"):
                    with self.assertRaises(SystemExit) as cm:
                        main_entry(["prompts", "remove", "coder"])
                    self.assertEqual(cm.exception.code, 0)
                self.assertFalse(installed.exists())

    def test_prompts_show_missing_exits_with_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with mock.patch.dict(os.environ, {"PYAGENT_USER_DIR": temp_dir}):
                with mock.patch("sys.stderr") as mock_stderr:
                    with self.assertRaises(SystemExit) as cm:
                        main_entry(["prompts", "show", "missing"])

        self.assertEqual(cm.exception.code, 1)
        mock_stderr.write.assert_called()

# ... (remaining file) ...


class DummyClient:
    def __init__(self, responses: list[list[dict]]):
        self.responses = responses
        self.calls = 0
        self.seen_tools: list[object] = []
        self.seen_messages: list[list[dict[str, Any]]] = []

    def chat_stream(self, messages, tools=None):
        self.seen_tools.append(tools)
        self.seen_messages.append([dict(message) for message in messages])
        response = self.responses[self.calls]
        self.calls += 1
        for chunk in response:
            yield chunk


class ModelListClient:
    def __init__(self, payload: dict[str, object]):
        self.payload = payload

    def list_models(self):
        return self.payload


class FakeOpenAICompletions:
    def __init__(self, stream=None):
        self.stream = stream or []
        self.last_create = None

    def create(self, **kwargs):
        self.last_create = kwargs
        return self.stream


class FakeOpenAIResponses:
    def __init__(self, streams=None):
        self.streams = list(streams or [[]])
        self.create_calls: list[dict[str, Any]] = []

    @property
    def last_create(self):
        return self.create_calls[-1] if self.create_calls else None

    def create(self, **kwargs):
        self.create_calls.append(kwargs)
        index = min(len(self.create_calls) - 1, len(self.streams) - 1)
        return self.streams[index]


class FakeOpenAIModels:
    def __init__(self, response=None):
        self.response = response or SimpleNamespace(data=[])

    def list(self):
        return self.response


class FakeOpenAIClient:
    def __init__(self, stream=None, models_response=None, response_streams=None):
        self.chat = SimpleNamespace(
            completions=FakeOpenAICompletions(stream=stream))
        self.responses = FakeOpenAIResponses(streams=response_streams)
        self.models = FakeOpenAIModels(response=models_response)
        self.closed = False

    def close(self):
        self.closed = True


def make_chunk(content=None, tool_calls=None, reasoning=None, reasoning_field="reasoning_content"):
    delta = SimpleNamespace(
        content=content, tool_calls=tool_calls or [])
    if reasoning is not None:
        setattr(delta, reasoning_field, reasoning)
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=delta,
                finish_reason=None,
                index=0,
            )
        ]
    )


def make_tool_call_delta(index: int, id: str | None = None, name: str | None = None, arguments: str | None = None):
    return SimpleNamespace(
        index=index,
        id=id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def make_response_event(event_type: str, **kwargs):
    return SimpleNamespace(type=event_type, **kwargs)


class PyAgentUiContextTests(unittest.TestCase):
    def test_context_status_reports_default_sources_and_loaded_skills(self) -> None:
        app = PyAgentApp()
        app.project_context = "global and project context"
        app.context_sources = [
            SimpleNamespace(scope=GLOBAL_SCOPE, label="~/.pyagent/AGENTS.md"),
            SimpleNamespace(scope=GLOBAL_SCOPE,
                            label="~/.pyagent/skills/manual.md"),
            SimpleNamespace(scope=PROJECT_SCOPE, label="AGENTS.md"),
            SimpleNamespace(scope=PROJECT_SCOPE, label="skills/project.md"),
        ]
        app.project_context_files = [
            source.label for source in app.context_sources]
        app.agent.project_context = app.project_context
        app.agent.project_context_files = app.project_context_files
        app.loaded_user_skills = [
            "user:manual.md", "project:skills/project.md"]

        status = app._context_status_text()

        self.assertIn("Loaded instruction context:", status)
        self.assertIn("- User-global default sources:", status)
        self.assertIn("  - `~/.pyagent/AGENTS.md`", status)
        self.assertIn("- Project default sources:", status)
        self.assertIn("  - `AGENTS.md`", status)
        self.assertIn(
            "- Skills loaded into system prompt this session: `2`", status)
        self.assertIn("  - `user:manual.md`", status)
        self.assertIn("  - `project:skills/project.md`", status)
        self.assertIn("- Loaded user skill sources:", status)
        self.assertIn("  - `~/.pyagent/skills/manual.md`", status)
        self.assertIn("- Loaded project skill sources:", status)
        self.assertIn("  - `skills/project.md`", status)


class AgentTests(unittest.TestCase):
    def _run_two_tool_sequence(
        self,
        first_result: str,
        second_result: str,
    ) -> tuple[Agent, list[dict[str, Any]]]:
        registry = ToolRegistry(
            [
                ToolSpec(
                    name="first_tool",
                    description="Return the first result",
                    parameters={"type": "object", "properties": {}},
                    handler=lambda **_: first_result,
                ),
                ToolSpec(
                    name="second_tool",
                    description="Return the second result",
                    parameters={"type": "object", "properties": {}},
                    handler=lambda **_: second_result,
                ),
            ]
        )
        config = AppConfig(max_iterations=3)
        agent = Agent(config=config, tool_registry=registry)
        agent.client = DummyClient(
            [
                [
                    {
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function": {"name": "first_tool", "arguments": {}},
                            }
                        ]
                    }
                ],
                [
                    {
                        "tool_calls": [
                            {
                                "id": "call_2",
                                "function": {"name": "second_tool", "arguments": {}},
                            }
                        ]
                    }
                ],
                [{"content": "done"}],
            ]
        )
        events = list(agent.run("use two tools"))
        return agent, events

    @staticmethod
    def _tool_messages(request: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [message for message in request if message.get("role") == "tool"]

    def test_tools_disabled_omits_tool_definitions_and_updates_system_prompt(self) -> None:
        config = AppConfig(max_iterations=1, tools_enabled=False)
        agent = Agent(
            config=config, tool_registry=create_default_tool_registry(config))
        agent.client = DummyClient([[{"content": "Plain answer"}]])

        events = list(agent.run("Answer without tools"))

        self.assertEqual(agent.tools, [])
        self.assertIn("Tool calling is disabled", agent.messages[0]["content"])
        self.assertEqual(agent.client.seen_tools, [None])
        self.assertEqual(
            events[-1], {"type": "assistant_done", "content": "Plain answer"})

    def test_thinking_deltas_stay_out_of_answer_and_history(self) -> None:
        config = AppConfig(max_iterations=1)
        agent = Agent(
            config=config, tool_registry=create_default_tool_registry(config))
        agent.client = DummyClient(
            [[
                {"thinking": "Consider "},
                {"thinking": "the options."},
                {"content": "Final answer."},
            ]]
        )

        events = list(agent.run("Think it through"))

        thinking = "".join(
            event.get("delta", "")
            for event in events
            if event.get("type") == "thinking_delta"
        )
        content = "".join(
            event.get("delta", "")
            for event in events
            if event.get("type") == "content_delta"
        )
        self.assertEqual(thinking, "Consider the options.")
        self.assertEqual(content, "Final answer.")
        self.assertEqual(
            events[-1],
            {
                "type": "assistant_done",
                "content": "Final answer.",
                "thinking": "Consider the options.",
            },
        )
        self.assertEqual(
            agent.messages[-1],
            {"role": "assistant", "content": "Final answer."},
        )

    def test_builtin_tools_disabled_omits_builtins_but_keeps_tool_calling_enabled(self) -> None:
        config = AppConfig(max_iterations=1, builtin_tools_enabled=False)
        external = ToolSpec(
            name="echo_tool",
            description="Echo tool",
            parameters={"type": "object", "properties": {}},
            handler=lambda **_: "external",
        )
        agent = Agent(
            config=config,
            tool_registry=create_default_tool_registry(
                config, external_specs=[external]),
        )
        agent.client = DummyClient([[{"content": "Plain answer"}]])

        events = list(agent.run("Answer with external tools only"))

        self.assertEqual(
            agent.tool_registry.names_by_origin(BUILTIN_ORIGIN), [])
        self.assertEqual(
            agent.tool_registry.names_by_origin(EXTERNAL_ORIGIN), ["echo_tool"])
        advertised_names = [
            tool["function"]["name"] for tool in agent.client.seen_tools[0]
        ]
        self.assertEqual(advertised_names, ["echo_tool"])
        self.assertIn("Built-in tools are disabled",
                      agent.messages[0]["content"])
        self.assertNotIn("Tool calling is disabled",
                         agent.messages[0]["content"])
        self.assertEqual(
            events[-1], {"type": "assistant_done", "content": "Plain answer"})

    def test_appends_tool_result_when_model_stops_after_intro(self) -> None:
        config = AppConfig(max_iterations=3)
        agent = Agent(
            config=config, tool_registry=create_default_tool_registry(config))
        agent.client = DummyClient(
            [
                [
                    {
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function": {
                                    "name": "list_files",
                                    "arguments": {"path": ".", "max_depth": 1},
                                },
                            }
                        ]
                    }
                ],
                [
                    {
                        "content": "The files and directories in the current working directory are:",
                    }
                ],
            ]
        )

        events = list(
            agent.run("What files are available in the current working directory?"))
        assistant_deltas = "".join(
            event.get("delta", "") for event in events if event.get("type") == "content_delta"
        )

        self.assertIn(
            "The files and directories in the current working directory are:",
            assistant_deltas,
        )
        self.assertIn("```text", assistant_deltas)
        self.assertIn("README.md", assistant_deltas)

    def test_negative_max_iterations_allows_unbounded_tool_loop(self) -> None:
        config = AppConfig(max_iterations=-1)
        agent = Agent(
            config=config, tool_registry=create_default_tool_registry(config))
        agent.client = DummyClient(
            [
                [
                    {
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "function": {
                                    "name": "list_files",
                                    "arguments": {"path": ".", "max_depth": 1},
                                },
                            }
                        ]
                    }
                ],
                [{"content": "Finished"}],
            ]
        )

        events = list(agent.run("Inspect the repository"))

        self.assertEqual(agent.client.calls, 2)
        self.assertEqual(
            events[-1], {"type": "assistant_done", "content": "Finished"})

    def test_tool_outputs_pass_through_unmodified_by_default(self) -> None:
        first_result = "A" * 300
        second_result = "B" * 300

        agent, _events = self._run_two_tool_sequence(
            first_result, second_result)

        third_request_tools = self._tool_messages(
            agent.client.seen_messages[2])
        self.assertEqual(
            [message["content"] for message in third_request_tools],
            [first_result, second_result],
        )
        self.assertEqual(
            [message["content"]
                for message in agent.messages if message.get("role") == "tool"],
            [first_result, second_result],
        )

    def test_set_model_updates_agent_and_client(self) -> None:
        agent = Agent(config=AppConfig(),
                      tool_registry=create_default_tool_registry(AppConfig()))

        agent.set_model("new-model")

        self.assertEqual(agent.current_profile().model, "new-model")
        self.assertEqual(agent.client.model, "new-model")

    def test_model_override_preserves_api_mode_and_http_transport_options(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            profile_path = os.path.join(temp_dir, "profiles.json")
            with open(profile_path, "w", encoding="utf-8") as file:
                json.dump(
                    {
                        "default_profile": "remote",
                        "profiles": {
                            "remote": {
                                "provider": "openai",
                                "api_mode": "responses",
                                "model": "gpt-4.1-mini",
                                "base_url": "https://example.com/v1",
                                "httpx_kwargs": {"verify": False},
                            }
                        },
                    },
                    file,
                )
            config = AppConfig(model_profiles_path=profile_path)
            agent = Agent(
                config=config,
                tool_registry=create_default_tool_registry(config),
            )

            agent.set_model("gpt-4.1")

        self.assertIsInstance(agent.client, OpenAIResponsesClient)
        self.assertEqual(agent.current_profile().api_mode, "responses")
        self.assertEqual(
            agent.current_profile().httpx_kwargs, {"verify": False})

    def test_set_profile_rebuilds_client(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            profile_path = os.path.join(temp_dir, "profiles.json")
            with open(profile_path, "w", encoding="utf-8") as file:
                json.dump(
                    {
                        "default_profile": "local",
                        "profiles": {
                            "local": {
                                "provider": "ollama",
                                "model": "qwen2.5-coder:7b",
                                "base_url": "http://localhost:11434",
                            },
                            "remote": {
                                "provider": "openai_compatible",
                                "model": "gpt-4.1-mini",
                                "base_url": "https://example.com/v1",
                                "api_key": "secret",
                            },
                        },
                    },
                    file,
                )

            agent = Agent(
                config=AppConfig(model_profiles_path=profile_path),
                tool_registry=create_default_tool_registry(
                    AppConfig(model_profiles_path=profile_path)),
            )
            agent.set_profile("remote")

        self.assertEqual(agent.current_profile().name, "remote")
        self.assertEqual(agent.current_profile().provider, "openai_compatible")
        self.assertEqual(agent.client.model, "gpt-4.1-mini")

    def test_available_models_uses_normalized_client_response(self) -> None:
        agent = Agent(config=AppConfig(),
                      tool_registry=create_default_tool_registry(AppConfig()))
        agent.client = ModelListClient(
            {"models": ["llama3.1", "qwen2.5-coder:7b"]})

        names, error = agent.available_models()

        self.assertIsNone(error)
        self.assertEqual(names, ["llama3.1", "qwen2.5-coder:7b"])

    def test_reload_profiles_refreshes_store_from_disk(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            profile_path = os.path.join(temp_dir, "profiles.json")
            with open(profile_path, "w", encoding="utf-8") as file:
                json.dump(
                    {
                        "default_profile": "local",
                        "profiles": {
                            "local": {
                                "provider": "ollama",
                                "model": "qwen2.5-coder:7b",
                                "base_url": "http://localhost:11434",
                            }
                        },
                    },
                    file,
                )

            config = AppConfig(model_profiles_path=profile_path)
            agent = Agent(
                config=config, tool_registry=create_default_tool_registry(config))

            with open(profile_path, "w", encoding="utf-8") as file:
                json.dump(
                    {
                        "default_profile": "remote",
                        "profiles": {
                            "remote": {
                                "provider": "openai_compatible",
                                "model": "gpt-4.1-mini",
                                "base_url": "https://example.com/v1",
                                "api_key": "secret",
                            }
                        },
                    },
                    file,
                )

            agent.reload_profiles()

        self.assertEqual(agent.current_profile().name, "remote")
        self.assertEqual(agent.current_profile().model, "gpt-4.1-mini")


class UiCommandTests(unittest.TestCase):
    def test_chat_message_detects_long_lines_in_fenced_code_blocks(self) -> None:
        message = ChatMessage(
            "assistant",
            "Here is code:\n\n```python\n" + ("x" * 200) + "\n```",
            finalized=True,
        )

        self.assertTrue(message._has_long_code_block_line())

    def test_unknown_command_suggests_close_match(self) -> None:
        app = PyAgentApp()

        message = app._unknown_command_message("/stats")

        self.assertIn("Did you mean `/status`?", message)

    def test_context_status_text_reports_loaded_files(self) -> None:
        app = PyAgentApp()
        app.agent.project_context = "alpha\nbeta"
        app.context_sources = [
            SimpleNamespace(scope=PROJECT_SCOPE, label="AGENTS.md"),
            SimpleNamespace(scope=PROJECT_SCOPE, label="skills/testing.md"),
        ]
        app.project_context_files = [
            source.label for source in app.context_sources]
        app.agent.project_context_files = app.project_context_files

        text = app._context_status_text()

        self.assertIn("Files loaded: `2`", text)
        self.assertIn("AGENTS.md", text)
        self.assertIn("skills/testing.md", text)

    def test_help_text_mentions_history_search_context_and_prompt_keys(self) -> None:
        app = PyAgentApp()

        text = app._command_help_text()

        self.assertIn("`/context`", text)
        self.assertIn("`/history search <text>`", text)
        self.assertIn("`/max_iterations <n|-1>`", text)
        self.assertIn("`/tools on|off`", text)
        self.assertIn("`Enter`", text)
        self.assertIn("`Shift+Enter`", text)
        self.assertIn("`Ctrl+P` / `Ctrl+N`", text)

    def test_prebuilt_definition_agent_initializes_tui_runtime_state(self) -> None:
        workspace = Path("/tmp/definition-workspace")
        fake_agent = mock.Mock()
        fake_agent.workspace = workspace
        fake_agent.config = SimpleNamespace(
            user_dir="/tmp/user", tools_enabled=True
        )
        fake_agent.project_context = "definition context"
        fake_agent.project_context_files = ["AGENTS.md", "skills/review.md"]
        fake_agent.bus.loaded_extensions.return_value = []
        definition = SimpleNamespace(name="reviewer", revision=4)
        validation = SimpleNamespace(
            resolved={"skills": ["project:skills/review.md"]},
            warnings=("runner warning",),
        )
        context_sources = [
            SimpleNamespace(scope=PROJECT_SCOPE, label="AGENTS.md"),
            SimpleNamespace(scope=PROJECT_SCOPE, label="skills/review.md"),
        ]

        with mock.patch("pyagent.ui.Agent") as mock_agent_class, mock.patch(
            "pyagent.ui.load_full_context",
            return_value=("definition context", context_sources),
        ) as mock_load_context:
            app = PyAgentApp(
                agent=fake_agent,
                agent_definition=definition,
                agent_validation=validation,
            )

        mock_agent_class.assert_not_called()
        mock_load_context.assert_called_once_with(
            workspace,
            user_dir="/tmp/user",
            loaded_user_skills=["project:skills/review.md"],
        )
        fake_agent.load_extensions.assert_called_once_with()
        self.assertIs(app.agent, fake_agent)
        self.assertEqual(
            app.loaded_user_skills, ["project:skills/review.md"]
        )
        self.assertEqual(app.project_context, "definition context")
        self.assertIn("reviewer r4", app._status_summary())
        self.assertIn("runner warning", app._definition_startup_note())

    def test_definition_mode_blocks_runtime_setting_overrides(self) -> None:
        app = PyAgentApp()
        app.agent_definition = SimpleNamespace(name="reviewer", revision=2)
        notes: list[str] = []
        app._add_system_note = notes.append
        app.agent.set_profile = mock.Mock()
        app.agent.set_model = mock.Mock()
        original_tools_enabled = app.agent.config.tools_enabled
        original_max_iterations = app.agent.config.max_iterations

        commands = [
            "/profile another-profile",
            "/model another-model",
            "/skills load review.md",
            "/tools off",
            "/max_iterations 2",
            "/profiles reload",
            "/reload_profiles",
        ]
        for command in commands:
            with self.subTest(command=command):
                self.assertTrue(app._handle_slash_command(command))
                self.assertIn("controls this setting", notes[-1])

        app.agent.set_profile.assert_not_called()
        app.agent.set_model.assert_not_called()
        self.assertEqual(app.agent.config.tools_enabled,
                         original_tools_enabled)
        self.assertEqual(
            app.agent.config.max_iterations, original_max_iterations
        )
        self.assertEqual(app.loaded_user_skills, [])

    def test_definition_context_reload_uses_agent_workspace(self) -> None:
        app = PyAgentApp()
        workspace = Path("/tmp/definition-workspace")
        app.agent.workspace = workspace
        app.loaded_user_skills = ["project:skills/review.md"]
        app.agent.set_project_context = mock.Mock()
        app._add_system_note = mock.Mock()
        app._set_status = mock.Mock()
        sources = [SimpleNamespace(scope=PROJECT_SCOPE, label="AGENTS.md")]

        with mock.patch(
            "pyagent.commands.load_full_context",
            return_value=("workspace context", sources),
        ) as mock_load_context:
            self.assertTrue(app._handle_slash_command("/reload_context"))

        mock_load_context.assert_called_once_with(
            workspace,
            user_dir=app.agent.config.user_dir,
            loaded_user_skills=["project:skills/review.md"],
        )
        app.agent.set_project_context.assert_called_once_with(
            "workspace context", ["AGENTS.md"]
        )

    def test_tools_command_toggles_runtime_tools_and_resets_conversation(self) -> None:
        app = PyAgentApp()
        notes: list[str] = []
        statuses: list[str] = []
        app._add_system_note = notes.append
        app._set_status = statuses.append
        app.agent.add_message("user", "hello")

        handled = app._handle_slash_command("/tools off")

        self.assertTrue(handled)
        self.assertFalse(app.agent.config.tools_enabled)
        self.assertEqual(app.agent.tools, [])
        self.assertEqual(len(app.agent.messages), 1)
        self.assertIn("Tool calling is disabled",
                      app.agent.messages[0]["content"])
        self.assertIn("Tools disabled for this session", notes[-1])
        self.assertTrue(statuses)

        handled = app._handle_slash_command("/tools on")

        self.assertTrue(handled)
        self.assertTrue(app.agent.config.tools_enabled)
        self.assertGreater(len(app.agent.tools), 0)
        self.assertEqual(len(app.agent.messages), 1)
        self.assertNotIn("Tool calling is disabled",
                         app.agent.messages[0]["content"])
        self.assertIn("Tools enabled for this session", notes[-1])

    def test_profile_add_command_saves_responses_api_mode(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            profile_path = Path(temp_dir) / "profiles.json"
            profile_path.write_text(
                json.dumps(
                    {
                        "default_profile": "local",
                        "profiles": {
                            "local": {
                                "provider": "ollama",
                                "model": "qwen",
                            }
                        },
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ,
                {"PYAGENT_MODEL_PROFILES_PATH": str(profile_path)},
            ):
                app = PyAgentApp()
                notes: list[str] = []
                app._add_system_note = notes.append
                app._set_status = lambda _text: None

                handled = app._handle_slash_command(
                    "/profile add remote provider=openai model=gpt-4.1-mini "
                    "api_mode=responses switch=true"
                )

                store = load_profile_store(str(profile_path))

        self.assertTrue(handled)
        self.assertEqual(store.get("remote").api_mode, "responses")
        self.assertIsInstance(app.agent.client, OpenAIResponsesClient)
        self.assertIn("API mode: `responses`", notes[-1])

    def test_status_command_reports_agent_tool_loop_max_iterations(self) -> None:
        app = PyAgentApp()
        app.agent.config.max_iterations = 7
        notes: list[str] = []
        app._add_system_note = notes.append

        handled = app._handle_slash_command("/status")

        self.assertTrue(handled)
        self.assertIn("Agent tool-loop max iterations: `7`", notes[-1])

    def test_max_iterations_command_updates_runtime_limit(self) -> None:
        app = PyAgentApp()
        notes: list[str] = []
        statuses: list[str] = []
        app._add_system_note = notes.append
        app._set_status = statuses.append

        handled = app._handle_slash_command("/max_iterations 20")

        self.assertTrue(handled)
        self.assertEqual(app.agent.config.max_iterations, 20)
        self.assertIn("Set agent tool-loop max iterations to `20`", notes[-1])
        self.assertTrue(statuses)

    def test_max_iterations_command_accepts_infinite(self) -> None:
        app = PyAgentApp()
        notes: list[str] = []
        app._add_system_note = notes.append
        app._set_status = lambda _text: None

        handled = app._handle_slash_command("/max_iterations -1")

        self.assertTrue(handled)
        self.assertEqual(app.agent.config.max_iterations, -1)
        self.assertIn("`-1` (infinite)", notes[-1])

    def test_max_iterations_command_rejects_invalid_values(self) -> None:
        app = PyAgentApp()
        notes: list[str] = []
        app._add_system_note = notes.append

        handled = app._handle_slash_command("/max_iterations 0")

        self.assertTrue(handled)
        self.assertIn("positive integer or `-1` for infinite", notes[-1])

    def test_skills_load_and_unload_resolve_nested_skill_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            skill_path = Path(temp_dir) / "skills" / "lint" / "SKILL.md"
            skill_path.parent.mkdir(parents=True, exist_ok=True)
            skill_path.write_text(
                "---\nname: lint\ndescription: Lint guidance.\n---\n\nlint rules\n",
                encoding="utf-8")

            app = PyAgentApp()
            app.agent.config.user_dir = temp_dir
            notes: list[str] = []
            statuses: list[str] = []
            app._add_system_note = notes.append
            app._set_status = statuses.append
            app._reload_context_details = lambda: "Reloaded context."

            self.assertIsNone(resolve_available_skill(
                "python/lint", temp_dir, user_dir=temp_dir))
            self.assertEqual(resolve_available_skill(
                "lint", temp_dir, user_dir=temp_dir).name, "lint")

            handled = app._handle_slash_command("/skills load lint")

            self.assertTrue(handled)
            self.assertIn("user:lint", app.loaded_user_skills)
            self.assertIn("Loaded skill `user:lint`", notes[-1])
            self.assertTrue(statuses)

            handled = app._handle_slash_command(
                "/skills unload lint")

            self.assertTrue(handled)
            self.assertNotIn("user:lint", app.loaded_user_skills)
            self.assertIn("Unloaded skill `user:lint`", notes[-1])


class ConfigTests(unittest.TestCase):
    def test_from_env_reads_tools_enabled_flag(self) -> None:
        previous = os.environ.get("PYAGENT_TOOLS_ENABLED")
        try:
            os.environ["PYAGENT_TOOLS_ENABLED"] = "false"
            config = AppConfig.from_env()
        finally:
            if previous is None:
                os.environ.pop("PYAGENT_TOOLS_ENABLED", None)
            else:
                os.environ["PYAGENT_TOOLS_ENABLED"] = previous

        self.assertFalse(config.tools_enabled)

    def test_from_env_reads_builtin_and_user_tools_enabled_flags(self) -> None:
        previous_builtin = os.environ.get("PYAGENT_BUILTIN_TOOLS_ENABLED")
        previous_user = os.environ.get("PYAGENT_USER_TOOLS_ENABLED")
        try:
            os.environ["PYAGENT_BUILTIN_TOOLS_ENABLED"] = "false"
            os.environ["PYAGENT_USER_TOOLS_ENABLED"] = "false"
            config = AppConfig.from_env()
        finally:
            if previous_builtin is None:
                os.environ.pop("PYAGENT_BUILTIN_TOOLS_ENABLED", None)
            else:
                os.environ["PYAGENT_BUILTIN_TOOLS_ENABLED"] = previous_builtin
            if previous_user is None:
                os.environ.pop("PYAGENT_USER_TOOLS_ENABLED", None)
            else:
                os.environ["PYAGENT_USER_TOOLS_ENABLED"] = previous_user

        self.assertFalse(config.builtin_tools_enabled)
        self.assertFalse(config.user_tools_enabled)

    def test_from_env_reads_compaction_settings(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "PYAGENT_COMPACTION": "on",
                "PYAGENT_CONTEXT_WINDOW": "32000",
                "PYAGENT_COMPACTION_SOFT_TOKENS": "10000",
                "PYAGENT_COMPACTION_HARD_TOKENS": "14000",
                "PYAGENT_COMPACTION_KEEP_RECENT_TOKENS": "4000",
                "PYAGENT_COMPACTION_MAX_SUMMARY_TOKENS": "512",
                "PYAGENT_COMPACTION_MODEL": "cheap-model",
            },
        ):
            config = AppConfig.from_env()

        self.assertTrue(config.compaction_enabled)
        self.assertEqual(config.context_window, 32000)
        self.assertEqual(config.compaction_soft_tokens, 10000)
        self.assertEqual(config.compaction_hard_tokens, 14000)
        self.assertEqual(config.compaction_keep_recent_tokens, 4000)
        self.assertEqual(config.compaction_max_summary_tokens, 512)
        self.assertEqual(config.compaction_model, "cheap-model")


class ExtensionCliTests(unittest.TestCase):
    def _run_cli(self, argv: list[str], user_dir: str) -> str:
        output = io.StringIO()
        with mock.patch.dict(os.environ, {"PYAGENT_USER_DIR": user_dir}):
            with contextlib.redirect_stdout(output):
                try:
                    pyagent_main(argv)
                except SystemExit as exc:
                    if exc.code not in (0, None):
                        raise
        return output.getvalue().strip()

    def test_extensions_list_reports_enabled_and_disabled_extensions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ext_dir = Path(td) / "extensions"
            disabled_dir = ext_dir / "disabled"
            (ext_dir / "active").mkdir(parents=True)
            (ext_dir / "active" /
             "__init__.py").write_text("def register(bus, name): pass\n")
            disabled_dir.mkdir()
            (disabled_dir / "resting.py").write_text("def register(bus, name): pass\n")

            output = self._run_cli(["extensions", "list"], td)

        self.assertIn("- active [enabled]", output)
        self.assertIn("- resting [disabled]", output)

    def test_extensions_enable_and_disable_move_extension_on_disk(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ext_dir = Path(td) / "extensions"
            (ext_dir / "demo").mkdir(parents=True)
            (ext_dir / "demo" / "__init__.py").write_text("def register(bus, name): pass\n")

            disabled = self._run_cli(["extensions", "disable", "demo"], td)
            self.assertIn("Disabled extension `demo`", disabled)
            self.assertFalse((ext_dir / "demo").exists())
            self.assertTrue((ext_dir / "disabled" / "demo").exists())

            enabled = self._run_cli(["extensions", "enable", "demo"], td)
            self.assertIn("Enabled extension `demo`", enabled)
            self.assertTrue((ext_dir / "demo").exists())
            self.assertFalse((ext_dir / "disabled" / "demo").exists())

    def test_tools_enable_and_disable_move_tool_on_disk(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tools_dir = Path(td) / "tools"
            tools_dir.mkdir(parents=True)
            (tools_dir / "echo.py").write_text("# placeholder\n")

            disabled = self._run_cli(["tools", "disable", "echo.py"], td)
            self.assertIn("Disabled tool `echo.py`", disabled)
            self.assertFalse((tools_dir / "echo.py").exists())
            self.assertTrue((tools_dir / "disabled" / "echo.py").exists())

            enabled = self._run_cli(
                ["tools", "enable", str(
                    tools_dir / "disabled" / "echo.py")], td
            )
            self.assertIn("Enabled tool `echo.py`", enabled)
            self.assertTrue((tools_dir / "echo.py").exists())
            self.assertFalse((tools_dir / "disabled" / "echo.py").exists())


class LlmClientTests(unittest.TestCase):
    def test_build_chat_client_chooses_provider_implementation(self) -> None:
        ollama_profile = ModelProfile(
            name="local",
            provider="ollama",
            model="llama3.1",
            base_url="http://localhost:11434",
        )
        openai_profile = ModelProfile(
            name="remote",
            provider="openai_compatible",
            model="gpt-4.1-mini",
            base_url="https://example.com/v1",
            api_key="secret",
        )
        responses_profile = ModelProfile(
            name="responses",
            provider="openai",
            model="gpt-4.1-mini",
            base_url="https://api.openai.com/v1",
            api_mode="responses",
            api_key="secret",
        )

        self.assertIsInstance(build_chat_client(ollama_profile), OllamaClient)
        self.assertIsInstance(build_chat_client(
            openai_profile), OpenAICompatibleClient)
        self.assertNotIsInstance(build_chat_client(
            openai_profile), OpenAIResponsesClient)
        self.assertIsInstance(build_chat_client(
            responses_profile), OpenAIResponsesClient)

    def test_openai_compatible_stream_assembles_tool_calls(self) -> None:
        profile = ModelProfile(
            name="remote",
            provider="openai_compatible",
            model="gpt-4.1-mini",
            base_url="https://example.com/v1",
            api_key="secret",
        )
        client = OpenAICompatibleClient(profile=profile)
        fake_sdk_client = FakeOpenAIClient(
            stream=[
                make_chunk(content="Hello"),
                make_chunk(
                    tool_calls=[
                        make_tool_call_delta(
                            index=0,
                            id="call_1",
                            name="search_text",
                            arguments='{"query":',
                        )
                    ]
                ),
                make_chunk(
                    tool_calls=[
                        make_tool_call_delta(
                            index=0,
                            arguments='"PyAgent"}',
                        )
                    ]
                ),
            ]
        )
        client._client_factory = lambda **kwargs: fake_sdk_client

        chunks = list(client.chat_stream(messages=[], tools=[]))

        self.assertEqual(chunks[0], {"content": "Hello"})
        self.assertEqual(chunks[1]["tool_calls"][0]
                         ["function"]["name"], "search_text")
        self.assertEqual(
            chunks[1]["tool_calls"][0]["function"]["arguments"],
            '{"query":"PyAgent"}',
        )
        self.assertEqual(
            fake_sdk_client.chat.completions.last_create["model"], "gpt-4.1-mini")
        self.assertEqual(
            fake_sdk_client.chat.completions.last_create["messages"], [])

    def test_openai_compatible_stream_emits_reasoning_deltas(self) -> None:
        profile = ModelProfile(
            name="remote",
            provider="openai_compatible",
            model="reasoning-model",
            base_url="https://example.com/v1",
            api_key="secret",
        )
        client = OpenAICompatibleClient(profile=profile)
        fake_sdk_client = FakeOpenAIClient(
            stream=[
                make_chunk(reasoning="Consider "),
                make_chunk(reasoning="the options.",
                           reasoning_field="reasoning"),
                make_chunk(content="Answer"),
            ]
        )
        client._client_factory = lambda **kwargs: fake_sdk_client

        chunks = list(client.chat_stream(messages=[], tools=[]))

        self.assertEqual(
            chunks,
            [
                {"thinking": "Consider "},
                {"thinking": "the options."},
                {"content": "Answer"},
            ],
        )

    def test_openai_compatible_thinking_effort_sets_reasoning_effort(self) -> None:
        profile = ModelProfile(
            name="remote",
            provider="openai_compatible",
            model="reasoning-model",
            base_url="https://example.com/v1",
            api_key="secret",
            thinking="high",
        )
        client = OpenAICompatibleClient(profile=profile)
        fake_sdk_client = FakeOpenAIClient(
            stream=[make_chunk(content="Answer")]
        )
        client._client_factory = lambda **kwargs: fake_sdk_client

        list(client.chat_stream(messages=[], tools=[]))

        self.assertEqual(
            fake_sdk_client.chat.completions.last_create["reasoning_effort"],
            "high",
        )

    def test_openai_compatible_usage_includes_reasoning_tokens(self) -> None:
        profile = ModelProfile(
            name="remote",
            provider="openai_compatible",
            model="reasoning-model",
            base_url="https://example.com/v1",
            api_key="secret",
        )
        usage_chunk = SimpleNamespace(
            choices=[],
            usage=SimpleNamespace(
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15,
                completion_tokens_details=SimpleNamespace(
                    reasoning_tokens=3),
            ),
        )
        client = OpenAICompatibleClient(profile=profile)
        client._client_factory = lambda **kwargs: FakeOpenAIClient(
            stream=[make_chunk(content="Answer"), usage_chunk]
        )

        chunks = list(client.chat_stream(messages=[], tools=[]))

        self.assertEqual(
            chunks[-1],
            {
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                    "reasoning_tokens": 3,
                }
            },
        )

    def test_responses_stream_adapts_messages_tools_text_and_function_calls(self) -> None:
        profile = ModelProfile(
            name="responses",
            provider="openai",
            model="gpt-4.1-mini",
            base_url="https://api.openai.com/v1",
            api_mode="responses",
            api_key="secret",
        )
        response_output = [
            {"type": "reasoning", "id": "rs_1", "summary": []},
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "search_text",
                "arguments": '{"query":"PyAgent"}',
                "status": "completed",
            },
        ]
        fake_sdk_client = FakeOpenAIClient(
            response_streams=[
                [
                    make_response_event(
                        "response.output_text.delta", delta="Hello"),
                    make_response_event(
                        "response.output_item.done",
                        output_index=1,
                        item=response_output[1],
                    ),
                    make_response_event(
                        "response.completed",
                        response=SimpleNamespace(output=response_output),
                    ),
                ]
            ]
        )
        client = OpenAIResponsesClient(profile)
        client._client_factory = lambda **kwargs: fake_sdk_client
        messages = [
            {"role": "system", "content": "Be precise."},
            {"role": "user", "content": "Find PyAgent"},
        ]
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "search_text",
                    "description": "Search files",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                    },
                },
            }
        ]

        chunks = list(client.chat_stream(messages, tools))

        self.assertEqual(chunks[0], {"content": "Hello"})
        self.assertEqual(
            chunks[1],
            {
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "search_text",
                            "arguments": '{"query":"PyAgent"}',
                        },
                    }
                ]
            },
        )
        request = fake_sdk_client.responses.last_create
        self.assertEqual(request["model"], "gpt-4.1-mini")
        self.assertIs(request["store"], False)
        self.assertEqual(request["instructions"], "Be precise.")
        self.assertEqual(
            request["input"], [{"role": "user", "content": "Find PyAgent"}])
        self.assertEqual(
            request["tools"],
            [
                {
                    "type": "function",
                    "name": "search_text",
                    "description": "Search files",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                    },
                    "strict": False,
                }
            ],
        )

    def test_responses_stream_emits_reasoning_summary_and_effort(self) -> None:
        profile = ModelProfile(
            name="responses",
            provider="openai",
            model="gpt-5-mini",
            base_url="https://api.openai.com/v1",
            api_mode="responses",
            api_key="secret",
            thinking="medium",
        )
        fake_sdk_client = FakeOpenAIClient(
            response_streams=[
                [
                    make_response_event(
                        "response.reasoning_summary_text.delta",
                        delta="Check the files.",
                    ),
                    make_response_event(
                        "response.output_text.delta", delta="Done."),
                    make_response_event(
                        "response.completed",
                        response=SimpleNamespace(output=[]),
                    ),
                ]
            ]
        )
        client = OpenAIResponsesClient(profile)
        client._client_factory = lambda **kwargs: fake_sdk_client

        chunks = list(client.chat_stream([], []))

        self.assertEqual(
            chunks,
            [{"thinking": "Check the files."}, {"content": "Done."}],
        )
        self.assertEqual(
            fake_sdk_client.responses.last_create["reasoning"],
            {"summary": "auto", "effort": "medium"},
        )

    def test_responses_client_preserves_reasoning_for_tool_continuation(self) -> None:
        profile = ModelProfile(
            name="responses",
            provider="openai",
            model="gpt-4.1-mini",
            base_url="https://api.openai.com/v1",
            api_mode="responses",
            api_key="secret",
        )
        first_output = [
            {"type": "reasoning", "id": "rs_1", "summary": []},
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "search_text",
                "arguments": '{"query":"PyAgent"}',
                "status": "completed",
            },
        ]
        fake_sdk_client = FakeOpenAIClient(
            response_streams=[
                [
                    make_response_event(
                        "response.completed",
                        response=SimpleNamespace(output=first_output),
                    )
                ],
                [
                    make_response_event(
                        "response.output_text.delta", delta="Found it."),
                    make_response_event(
                        "response.completed",
                        response=SimpleNamespace(output=[]),
                    ),
                ],
            ]
        )
        client = OpenAIResponsesClient(profile)
        client._client_factory = lambda **kwargs: fake_sdk_client

        first_chunks = list(
            client.chat_stream(
                [
                    {"role": "system", "content": "Be precise."},
                    {"role": "user", "content": "Find PyAgent"},
                ]
            )
        )
        second_chunks = list(
            client.chat_stream(
                [
                    {"role": "system", "content": "Be precise."},
                    {"role": "user", "content": "Find PyAgent"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "search_text",
                                    "arguments": '{"query":"PyAgent"}',
                                },
                            }
                        ],
                    },
                    {
                        "role": "tool",
                        "name": "search_text",
                        "tool_call_id": "call_1",
                        "content": "README.md:1:PyAgent",
                    },
                ]
            )
        )

        self.assertEqual(first_chunks[0]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(second_chunks, [{"content": "Found it."}])
        continuation_input = fake_sdk_client.responses.create_calls[1]["input"]
        self.assertIn(first_output[0], continuation_input)
        self.assertIn(first_output[1], continuation_input)
        self.assertEqual(
            continuation_input[-1],
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "README.md:1:PyAgent",
            },
        )
        self.assertNotIn(
            "previous_response_id", fake_sdk_client.responses.create_calls[1])
        self.assertTrue(
            all(
                request["store"] is False
                for request in fake_sdk_client.responses.create_calls
            )
        )

    def test_responses_client_normalizes_stream_errors(self) -> None:
        profile = ModelProfile(
            name="responses",
            provider="openai",
            model="gpt-4.1-mini",
            base_url="https://api.openai.com/v1",
            api_mode="responses",
            api_key="secret",
        )
        fake_sdk_client = FakeOpenAIClient(
            response_streams=[
                [make_response_event("error", message="request failed")]
            ]
        )
        client = OpenAIResponsesClient(profile)
        client._client_factory = lambda **kwargs: fake_sdk_client

        chunks = list(client.chat_stream([], []))

        self.assertEqual(chunks, [{"error": "request failed"}])

    def test_openai_compatible_list_models_parses_response(self) -> None:
        profile = ModelProfile(
            name="remote",
            provider="openai_compatible",
            model="gpt-4.1-mini",
            base_url="https://example.com/v1",
            api_key="secret",
        )
        client = OpenAICompatibleClient(profile=profile)
        client._client_factory = lambda **kwargs: FakeOpenAIClient(
            models_response=SimpleNamespace(
                data=[SimpleNamespace(id="gpt-4.1"),
                      SimpleNamespace(id="local-model")]
            )
        )

        payload = client.list_models()

        self.assertEqual(payload, {"models": ["gpt-4.1", "local-model"]})

    def test_openai_compatible_client_uses_empty_api_key_for_no_auth_servers(self) -> None:
        profile = ModelProfile(
            name="remote",
            provider="openai_compatible",
            model="gpt-4.1-mini",
            base_url="http://localhost:1234/v1",
        )
        client = OpenAICompatibleClient(profile=profile)
        captured: dict[str, object] = {}

        def factory(**kwargs):
            captured.update(kwargs)
            return FakeOpenAIClient(models_response=SimpleNamespace(data=[]))

        client._client_factory = factory
        payload = client.list_models()

        self.assertEqual(payload, {"models": []})
        self.assertEqual(captured["api_key"], "")
        self.assertEqual(captured["base_url"], "http://localhost:1234/v1")

    def test_openai_compatible_prepare_messages_skips_invalid_tool_sequences(self) -> None:
        profile = ModelProfile(
            name="remote",
            provider="openai_compatible",
            model="gpt-4.1-mini",
            base_url="https://example.com/v1",
            api_key="secret",
        )
        client = OpenAICompatibleClient(profile=profile)

        prepared = client._prepare_messages(
            [
                {"role": "system", "content": "system"},
                {
                    "role": "tool",
                    "name": "search_text",
                    "content": "orphaned",
                    "tool_call_id": "call_orphaned",
                },
                {"role": "user", "content": "hello"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "function": {"name": "search_text", "arguments": "{}"},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "name": "search_text",
                    "content": "kept",
                    "tool_call_id": "call_1",
                },
            ]
        )

        self.assertEqual([message["role"] for message in prepared], [
                         "system", "user", "assistant", "tool"])
        self.assertEqual(prepared[-1]["content"], "kept")

    def test_rebuild_client_closes_previous_client(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            profile_path = os.path.join(temp_dir, "profiles.json")
            with open(profile_path, "w", encoding="utf-8") as file:
                json.dump(
                    {
                        "default_profile": "local",
                        "profiles": {
                            "local": {
                                "provider": "ollama",
                                "model": "qwen2.5-coder:7b",
                                "base_url": "http://localhost:11434",
                            }
                        },
                    },
                    file,
                )

            agent = Agent(
                config=AppConfig(model_profiles_path=profile_path),
                tool_registry=create_default_tool_registry(
                    AppConfig(model_profiles_path=profile_path)),
            )
            old_client = FakeOpenAIClient()
            agent.client = old_client

            agent._rebuild_client()

        self.assertTrue(old_client.closed)


class ProfileStoreTests(unittest.TestCase):
    def test_load_profile_store_from_json(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "profiles.json")
            with open(path, "w", encoding="utf-8") as file:
                json.dump(
                    {
                        "default_profile": "vllm-local",
                        "profiles": {
                            "vllm-local": {
                                "provider": "vllm",
                                "model": "Qwen/Qwen2.5-Coder-32B-Instruct",
                                "base_url": "http://localhost:8000/v1",
                                "api_key_env": "VLLM_API_KEY",
                            }
                        },
                    },
                    file,
                )

            store = load_profile_store(path)

        self.assertEqual(store.default_profile, "vllm-local")
        self.assertEqual(store.get().provider, "openai_compatible")
        self.assertEqual(store.get().api_key_env, "VLLM_API_KEY")
        self.assertEqual(store.get().resolved_api_mode(), "chat_completions")

    def test_profile_thinking_round_trip_and_env_default(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "profiles.json")
            with open(path, "w", encoding="utf-8") as file:
                json.dump(
                    {
                        "default_profile": "reasoning",
                        "profiles": {
                            "reasoning": {
                                "provider": "openai",
                                "model": "gpt-5-mini",
                                "thinking": "high",
                            },
                            "plain": {
                                "provider": "ollama",
                                "model": "llama3.1",
                            },
                        },
                    },
                    file,
                )

            store = load_profile_store(path)
            self.assertEqual(store.get("reasoning").thinking, "high")
            self.assertEqual(store.get("plain").thinking, "off")
            save_profile_store(store)
            reloaded = load_profile_store(path)

        self.assertEqual(reloaded.get("reasoning").thinking, "high")
        self.assertEqual(reloaded.get("plain").thinking, "off")

    def test_environment_fallback_reads_thinking_mode(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "profiles.json")
            with mock.patch.dict(os.environ, {"PYAGENT_THINKING": "medium"}):
                store = load_profile_store(path)

        self.assertEqual(store.get().thinking, "medium")

    def test_profile_thinking_rejects_unknown_mode(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "profiles.json")
            with open(path, "w", encoding="utf-8") as file:
                json.dump(
                    {
                        "default_profile": "bad",
                        "profiles": {
                            "bad": {
                                "provider": "ollama",
                                "model": "llama3.1",
                                "thinking": "maximum",
                            }
                        },
                    },
                    file,
                )

            with self.assertRaisesRegex(ValueError, "Unsupported thinking mode"):
                load_profile_store(path)

    def test_profile_store_loads_responses_mode_and_chat_is_default(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "profiles.json")
            with open(path, "w", encoding="utf-8") as file:
                json.dump(
                    {
                        "default_profile": "responses",
                        "profiles": {
                            "responses": {
                                "provider": "openai",
                                "api_mode": "responses",
                                "model": "gpt-4.1-mini",
                                "base_url": "https://api.openai.com/v1",
                            },
                            "chat": {
                                "provider": "openai",
                                "model": "gpt-4.1-mini",
                                "base_url": "https://api.openai.com/v1",
                            },
                        },
                    },
                    file,
                )

            store = load_profile_store(path)

        self.assertEqual(store.get("responses").api_mode, "responses")
        self.assertEqual(store.get("chat").api_mode, "chat_completions")

    def test_profile_store_rejects_responses_mode_for_ollama(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "profiles.json")
            with open(path, "w", encoding="utf-8") as file:
                json.dump(
                    {
                        "default_profile": "bad",
                        "profiles": {
                            "bad": {
                                "provider": "ollama",
                                "api_mode": "responses",
                                "model": "qwen",
                            }
                        },
                    },
                    file,
                )

            with self.assertRaisesRegex(ValueError, "cannot use API mode"):
                load_profile_store(path)

    def test_environment_fallback_reads_api_mode(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "profiles.json")
            with mock.patch.dict(
                os.environ,
                {
                    "PYAGENT_PROVIDER": "openai",
                    "PYAGENT_MODEL": "gpt-4.1-mini",
                    "PYAGENT_API_MODE": "responses",
                },
            ):
                store = load_profile_store(path)

        self.assertEqual(store.get().api_mode, "responses")

    def test_update_and_save_profile_store_round_trips_profile(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "profiles.json")
            store = load_profile_store(path)
            profile = ModelProfile(
                name="openai-test",
                provider="openai_compatible",
                model="gpt-4.1-mini",
                base_url="https://example.com/v1",
                api_mode="responses",
                api_key_env="OPENAI_API_KEY",
                headers={"X-Test": "1"},
            )

            update_profile_store(store, profile, make_default=True)
            save_profile_store(store)
            reloaded = load_profile_store(path)

        self.assertEqual(reloaded.default_profile, "openai-test")
        self.assertEqual(reloaded.get().provider, "openai_compatible")
        self.assertEqual(reloaded.get().api_mode, "responses")
        self.assertEqual(reloaded.get().headers, {"X-Test": "1"})


class ToolTests(unittest.TestCase):
    def test_list_files_does_not_duplicate_directories(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            os.makedirs(os.path.join(temp_dir, "nested"), exist_ok=True)
            with open(os.path.join(temp_dir, "file.txt"), "w", encoding="utf-8") as file:
                file.write("hello")

            result = list_files(temp_dir, max_depth=2)

        self.assertEqual(result.count("nested/"), 1)
        self.assertIn("file.txt", result)

    def test_find_files_supports_substring_and_glob(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            open(os.path.join(temp_dir, "alpha.py"),
                 "w", encoding="utf-8").close()
            open(os.path.join(temp_dir, "beta.txt"),
                 "w", encoding="utf-8").close()

            substring_result = find_files("alpha", path=temp_dir)
            glob_result = find_files("*.txt", path=temp_dir)

        self.assertIn("alpha.py", substring_result)
        self.assertIn("beta.txt", glob_result)

    def test_search_text_returns_matching_lines(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with open(os.path.join(temp_dir, "notes.py"), "w", encoding="utf-8") as file:
                file.write("first line\nPyAgentApp lives here\nlast line\n")

            result = search_text("PyAgentApp", path=temp_dir, glob="*.py")

        self.assertIn("notes.py:2: PyAgentApp lives here", result)

    def test_search_text_single_file_path(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "note.txt")
            with open(path, "w", encoding="utf-8") as file:
                file.write("hello world\nsecond line\n")

            result = search_text("hello", path=path)
            with mock.patch("pyagent.tools.shutil.which", return_value=None):
                fallback_result = search_text("hello", path=path)

        self.assertIn("note.txt:1: hello world", result)
        self.assertIn("note.txt:1: hello world", fallback_result)

    def test_search_text_treats_query_literally_and_case_insensitively(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with open(os.path.join(temp_dir, "sample.txt"), "w", encoding="utf-8") as file:
                file.write(
                    "a.b literal\naxb not a literal match\nHELLO WORLD\n")

            cases = [
                ("a.b", ["a.b literal"], ["axb not a literal match"]),
                ("hello", ["HELLO WORLD"], []),
            ]
            for query, expected, unexpected in cases:
                for use_fallback in (False, True):
                    if use_fallback:
                        with mock.patch("pyagent.tools.shutil.which", return_value=None):
                            result = search_text(query, path=temp_dir)
                    else:
                        result = search_text(query, path=temp_dir)
                    for fragment in expected:
                        self.assertIn(fragment, result)
                    for fragment in unexpected:
                        self.assertNotIn(fragment, result)

    def test_search_text_query_starting_with_dash_is_not_a_flag(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with open(os.path.join(temp_dir, "dash.txt"), "w", encoding="utf-8") as file:
                file.write("-hello there\nunrelated\n")

            result = search_text("-hello", path=temp_dir)
            with mock.patch("pyagent.tools.shutil.which", return_value=None):
                fallback_result = search_text("-hello", path=temp_dir)

        for output in (result, fallback_result):
            self.assertIn("dash.txt:1: -hello there", output)
            self.assertNotIn("ripgrep", output.lower())

    def test_search_text_enforces_global_max_results(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            for index in range(5):
                with open(os.path.join(temp_dir, f"file{index}.txt"), "w", encoding="utf-8") as file:
                    file.write("matchme\n" * 10)

            for use_fallback in (False, True):
                if use_fallback:
                    with mock.patch("pyagent.tools.shutil.which", return_value=None):
                        result = search_text(
                            "matchme", path=temp_dir, max_results=7)
                else:
                    result = search_text(
                        "matchme", path=temp_dir, max_results=7)
                lines = [line for line in result.splitlines() if line.strip()]
                match_lines = [
                    line for line in lines if not line.startswith("...")]
                self.assertEqual(len(match_lines), 7)
                self.assertTrue(
                    any(line.startswith("... [showing first 7 matches")
                        for line in lines),
                    f"expected overflow marker, got: {result}",
                )

    def test_search_text_fallback_skips_hidden_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with open(os.path.join(temp_dir, ".hidden.txt"), "w", encoding="utf-8") as file:
                file.write("secret-token\n")
            with open(os.path.join(temp_dir, "visible.txt"), "w", encoding="utf-8") as file:
                file.write("secret-token\n")

            with mock.patch("pyagent.tools.shutil.which", return_value=None):
                result = search_text("secret-token", path=temp_dir)

        self.assertIn("visible.txt", result)
        self.assertNotIn(".hidden.txt", result)

    def test_find_files_skips_hidden_and_noise_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            os.makedirs(os.path.join(temp_dir, ".hidden"))
            os.makedirs(os.path.join(temp_dir, "node_modules", "pkg"))
            os.makedirs(os.path.join(temp_dir, "sub"))
            for path in (
                os.path.join(temp_dir, ".hidden", "secretmatch.txt"),
                os.path.join(temp_dir, ".dotfile_match.txt"),
                os.path.join(temp_dir, "node_modules", "pkg", "depmatch.txt"),
                os.path.join(temp_dir, "sub", "visiblematch.txt"),
            ):
                with open(path, "w", encoding="utf-8") as file:
                    file.write("x")

            result = find_files("match", path=temp_dir)

        self.assertIn("visiblematch.txt", result)
        self.assertNotIn("secretmatch", result)
        self.assertNotIn("depmatch", result)
        self.assertNotIn(".dotfile_match", result)

    def test_find_files_marks_overflow(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            for index in range(10):
                with open(os.path.join(temp_dir, f"match{index}.txt"), "w", encoding="utf-8") as file:
                    file.write("x")

            result = find_files("match", path=temp_dir, max_results=3)

        lines = [line for line in result.splitlines() if line.strip()]
        match_lines = [line for line in lines if not line.startswith("...")]
        self.assertEqual(len(match_lines), 3)
        self.assertTrue(
            any(line.startswith("... [showing first 3 matches") for line in lines))

    def test_list_files_skips_hidden_and_noise_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            os.makedirs(os.path.join(temp_dir, ".git", "objects"))
            os.makedirs(os.path.join(temp_dir, "node_modules"))
            os.makedirs(os.path.join(temp_dir, "keep"))
            for path in (
                os.path.join(temp_dir, ".git", "objects", "abc123"),
                os.path.join(temp_dir, "node_modules", "left-pad.js"),
                os.path.join(temp_dir, "keep", "visible.txt"),
                os.path.join(temp_dir, ".hidden_file.txt"),
            ):
                with open(path, "w", encoding="utf-8") as file:
                    file.write("x")

            result = list_files(temp_dir, max_depth=3)

        self.assertIn("keep/", result)
        self.assertIn("keep/visible.txt", result)
        self.assertNotIn(".git", result)
        self.assertNotIn("node_modules", result)
        self.assertNotIn(".hidden_file.txt", result)

    def test_list_files_stops_at_output_budget(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            for index in range(400):
                with open(
                    os.path.join(
                        temp_dir, f"file-{index:04d}-with-a-longish-name.txt"),
                    "w",
                    encoding="utf-8",
                ) as file:
                    file.write("x")

            result = list_files(temp_dir, max_depth=1)

        self.assertIn("[truncated", result)
        self.assertLessEqual(len(result), MAX_TOOL_OUTPUT_CHARS + 200)

    def test_write_file_leaves_no_temp_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "out.txt")
            write_file(path, "hello")
            write_file(path, "world")
            leftovers = [name for name in os.listdir(
                temp_dir) if name.startswith(".pyagent-")]
            with open(path, "r", encoding="utf-8") as file:
                content = file.read()

        self.assertEqual(content, "world")
        self.assertEqual(leftovers, [])

    def test_edit_file_leaves_no_temp_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "out.txt")
            with open(path, "w", encoding="utf-8") as file:
                file.write("hello world\n")
            edit_file(path, old_text="world", new_text="there")
            leftovers = [name for name in os.listdir(
                temp_dir) if name.startswith(".pyagent-")]

        self.assertEqual(leftovers, [])

    def test_bash_rejects_invalid_timeout(self) -> None:
        self.assertIn("integer", bash("echo hi", timeout="abc"))
        self.assertIn("positive", bash("echo hi", timeout=0))
        self.assertIn("positive", bash("echo hi", timeout=-5))

    def test_bash_timeout_clamped_to_config_max(self) -> None:
        config = AppConfig(bash_timeout_max=1, bash_blocked_substrings=())
        result = bash("sleep 5", timeout=9999, config=config)
        self.assertIn("timed out after 1 seconds", result)
        self.assertIn("clamped", result)

    def test_tool_registry_coerces_argument_types(self) -> None:
        captured = {}

        def handler(count: int, ratio: float, flag: bool, items: list, meta: dict) -> str:
            captured.update(
                count=count, ratio=ratio, flag=flag, items=items, meta=meta
            )
            return "ok"

        spec = ToolSpec(
            name="demo",
            description="demo tool",
            parameters={
                "type": "object",
                "properties": {
                    "count": {"type": "integer"},
                    "ratio": {"type": "number"},
                    "flag": {"type": "boolean"},
                    "items": {"type": "array"},
                    "meta": {"type": "object"},
                },
                "required": ["count"],
            },
            handler=handler,
        )
        registry = ToolRegistry(builtin_specs=[spec])

        result = registry.execute(
            "demo",
            {
                "count": "3",
                "ratio": "1.5",
                "flag": "yes",
                "items": '["a", "b"]',
                "meta": '{"k": "v"}',
            },
        )

        self.assertEqual(result, "ok")
        self.assertEqual(captured["count"], 3)
        self.assertEqual(captured["ratio"], 1.5)
        self.assertIs(captured["flag"], True)
        self.assertEqual(captured["items"], ["a", "b"])
        self.assertEqual(captured["meta"], {"k": "v"})

    def test_tool_registry_reports_missing_and_bad_arguments(self) -> None:
        spec = ToolSpec(
            name="demo",
            description="demo tool",
            parameters={
                "type": "object",
                "properties": {"count": {"type": "integer"}},
                "required": ["count"],
            },
            handler=lambda count: f"count={count}",
        )
        registry = ToolRegistry(builtin_specs=[spec])

        missing = registry.execute("demo", {})
        bad = registry.execute("demo", {"count": "not-a-number"})

        self.assertIn("missing required parameter 'count'", missing)
        self.assertIn("count", bad)
        self.assertIn("integer", bad)

    def test_tool_registry_drops_null_optional_arguments(self) -> None:
        captured = {}

        def handler(required_arg: str, optional_arg: str = "default") -> str:
            captured["optional_arg"] = optional_arg
            return "ok"

        spec = ToolSpec(
            name="demo",
            description="demo tool",
            parameters={
                "type": "object",
                "properties": {
                    "required_arg": {"type": "string"},
                    "optional_arg": {"type": "string"},
                },
                "required": ["required_arg"],
            },
            handler=handler,
        )
        registry = ToolRegistry(builtin_specs=[spec])

        result = registry.execute(
            "demo", {"required_arg": "x", "optional_arg": None})

        self.assertEqual(result, "ok")
        self.assertEqual(captured["optional_arg"], "default")

    def test_read_file_caps_large_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "big.txt")
            with open(path, "w", encoding="utf-8") as file:
                for line_number in range(2000):
                    file.write(f"line {line_number} {'x' * 80}\n")

            result = read_file(path)

        self.assertLessEqual(len(result), MAX_TOOL_OUTPUT_CHARS + 200)
        self.assertIn("[truncated", result)
        self.assertIn("start_line=", result)
        self.assertIn("1: line 0 ", result)

    def test_read_file_start_line_skips_earlier_content(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "many.txt")
            with open(path, "w", encoding="utf-8") as file:
                for line_number in range(20000):
                    file.write(f"line {line_number}\n")

            result = read_file(path, start_line=19998)

        self.assertIn("19998: line 19997", result)
        self.assertIn("20000: line 19999", result)
        self.assertNotIn("line 100\n", result)
        self.assertNotIn("[truncated", result)

    def test_read_file_rejects_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            result = read_file(temp_dir)

        self.assertIn("directory", result)

    def test_truncate_keeps_head_and_tail(self) -> None:
        text = "H" * 6000 + "M" * 6000 + "T" * 6000

        truncated = _truncate(text, 1000)

        self.assertTrue(truncated.startswith("H" * 500))
        self.assertTrue(truncated.endswith("T" * 500))
        self.assertIn("truncated 17000 characters", truncated)
        self.assertEqual(_truncate("short", 1000), "short")

    def test_edit_file_supports_multiple_replacements(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "sample.txt")
            with open(path, "w", encoding="utf-8") as file:
                file.write("hello world\nalpha beta\n")

            result = edit_file(
                path,
                edits=[
                    {"old_text": "hello", "new_text": "goodbye"},
                    {"old_text": "beta", "new_text": "gamma"},
                ],
            )

            with open(path, "r", encoding="utf-8") as file:
                updated = file.read()

        self.assertIn("Successfully edited", result)
        self.assertEqual(updated, "goodbye world\nalpha gamma\n")

    def test_append_file_appends_content(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "sample.txt")
            with open(path, "w", encoding="utf-8") as file:
                file.write("hello")

            append_file(path, " world")

            with open(path, "r", encoding="utf-8") as file:
                updated = file.read()

        self.assertEqual(updated, "hello world")

    def test_bash_blocks_dangerous_commands(self) -> None:
        config = AppConfig(bash_blocked_substrings=("rm -rf",))
        result = bash("rm -rf .", config=config)
        self.assertIn("blocked by shell safety policy", result)

    def test_bash_readonly_mode_allows_safe_commands_and_blocks_mutating_ones(self) -> None:
        config = AppConfig(
            bash_readonly_mode=True,
            bash_readonly_prefixes=("pwd", "ls"),
            bash_blocked_substrings=(),
        )
        allowed = bash("pwd", config=config)
        blocked = bash("echo hello", config=config)

        self.assertIn("exit_code: 0", allowed)
        self.assertIn("read-only mode", blocked)


class ProjectContextTests(unittest.TestCase):
    def test_discovers_agents_separately_from_project_skill_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base_path = os.path.realpath(temp_dir)
            os.makedirs(os.path.join(
                base_path, "skills", "python"), exist_ok=True)
            with open(os.path.join(base_path, "AGENTS.md"), "w", encoding="utf-8") as file:
                file.write("project rules")
            with open(os.path.join(base_path, "skills", "python", "SKILL.md"), "w", encoding="utf-8") as file:
                file.write(
                    "---\nname: python\ndescription: Python guidance.\n---\n\npython skill")

            instruction_files = [path.relative_to(base_path).as_posix()
                                 for path in discover_project_instruction_files(base_path)]
            skill_files = [path.relative_to(base_path).as_posix()
                           for path in (s.path for s in discover_skills(base_path).skills)]

        self.assertEqual(instruction_files, ["AGENTS.md"])
        self.assertEqual(
            skill_files, ["skills/python/SKILL.md"])

    def test_load_project_context_and_agent_reset_include_project_instructions(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with open(os.path.join(temp_dir, "AGENTS.md"), "w", encoding="utf-8") as file:
                file.write("Always run tests after edits.")

            context, files = load_project_context(temp_dir)
            agent = Agent(
                config=AppConfig(),
                tool_registry=create_default_tool_registry(AppConfig()),
                project_context=context,
                project_context_files=files,
            )

        self.assertEqual(files, ["AGENTS.md"])
        self.assertIn("Always run tests after edits.", context)
        self.assertIn("Always run tests after edits.",
                      agent.messages[0]["content"])

    def test_project_skills_are_not_loaded_by_default_but_can_be_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            project_dir = Path(temp_dir)
            (project_dir / "AGENTS.md").write_text("project rules", encoding="utf-8")
            (project_dir / "skills" / "review").mkdir(parents=True)
            (project_dir / "skills" / "review" / "SKILL.md").write_text(
                "---\nname: review\ndescription: Review checklist.\n---\n\nProject review checklist", encoding="utf-8"
            )

            default_context, default_sources = load_full_context(project_dir)
            explicit_context, explicit_sources = load_full_context(
                project_dir,
                loaded_user_skills=["project:review"],
            )

        self.assertIn("project rules", default_context)
        self.assertNotIn("Project review checklist", default_context)
        self.assertEqual(
            [source.label for source in default_sources], ["AGENTS.md"])
        self.assertIn("Project review checklist", explicit_context)
        self.assertEqual(
            [source.label for source in explicit_sources],
            ["AGENTS.md", "skills/review/SKILL.md"],
        )


def _write_external_tool_script(
    target_dir: Path,
    name: str,
    *,
    body: str | None = None,
    sleep_seconds: float = 0.0,
    fail_describe: bool = False,
    invalid_json: bool = False,
) -> Path:
    """Write a hand-parsed test tool script that mimics the external-tool contract."""
    target_dir.mkdir(parents=True, exist_ok=True)
    script_path = target_dir / f"{name}.py"
    describe_payload = json.dumps(
        {
            "name": name,
            "description": f"Test tool {name}",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Echo input"},
                },
                "required": ["text"],
            },
            "version": "1",
        }
    )
    if invalid_json:
        describe_output = "this-is-not-json"
    else:
        describe_output = describe_payload

    script_template = textwrap.dedent(
        f'''
        import json
        import sys
        import time

        SLEEP_SECONDS = {sleep_seconds!r}

        def main():
            if SLEEP_SECONDS:
                time.sleep(SLEEP_SECONDS)

            if len(sys.argv) < 2:
                sys.exit(2)

            command = sys.argv[1]
            if command == "describe":
                if {fail_describe!r}:
                    print("describe error", file=sys.stderr)
                    sys.exit(3)
                print({describe_output!r})
                return

            if command == "invoke":
                idx = sys.argv.index("--args")
                args = json.loads(sys.argv[idx + 1])
                print({body!r}.format(**args) if {body!r} else "echo:" + args.get("text", ""))
                return

            sys.exit(2)

        if __name__ == "__main__":
            main()
        '''
    ).lstrip()
    script_path.write_text(script_template, encoding="utf-8")
    return script_path


def _python_runner_command() -> list[str]:
    return [sys.executable]


def _python_runner_status() -> RunnerStatus:
    return RunnerStatus(
        name="python", available=True, executable=sys.executable, message=None
    )


class ExternalToolDiscoveryTests(unittest.TestCase):
    def test_discovers_scripts_and_caches_manifests(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            user_dir = Path(temp_dir)
            tools_dir = user_dir / "tools"
            _write_external_tool_script(tools_dir, "echo_tool")

            first = discover_external_tools(
                user_dir=user_dir,
                runner_command=_python_runner_command(),
                runner_status=_python_runner_status(),
                describe_timeout=5.0,
            )
            cache_path = user_dir / "tools" / ".cache" / "manifests.json"

            self.assertEqual(len(first.loaded), 1)
            self.assertEqual(first.loaded[0].manifest.name, "echo_tool")
            self.assertTrue(cache_path.is_file())

            with mock.patch("pyagent.external_tools._describe_script") as describe_mock:
                describe_mock.side_effect = AssertionError(
                    "should hit the schema cache for unchanged scripts"
                )
                second = discover_external_tools(
                    user_dir=user_dir,
                    runner_command=_python_runner_command(),
                    runner_status=_python_runner_status(),
                    describe_timeout=5.0,
                )

            self.assertEqual(len(second.loaded), 1)
            self.assertEqual(second.loaded[0].manifest.name, "echo_tool")

    def test_cache_invalidates_when_script_changes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            user_dir = Path(temp_dir)
            tools_dir = user_dir / "tools"
            script = _write_external_tool_script(tools_dir, "echo_tool")

            discover_external_tools(
                user_dir=user_dir,
                runner_command=_python_runner_command(),
                runner_status=_python_runner_status(),
                describe_timeout=5.0,
            )

            time.sleep(0.01)
            script.write_text(
                script.read_text(encoding="utf-8") + "\n# modification\n",
                encoding="utf-8",
            )

            with mock.patch(
                "pyagent.external_tools._describe_script",
                wraps=__import__("pyagent.external_tools", fromlist=[
                                 "_describe_script"])._describe_script,
            ) as describe_mock:
                discover_external_tools(
                    user_dir=user_dir,
                    runner_command=_python_runner_command(),
                    runner_status=_python_runner_status(),
                    describe_timeout=5.0,
                )

            self.assertEqual(describe_mock.call_count, 1)

    def test_describe_timeout_marks_tool_broken(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            user_dir = Path(temp_dir)
            tools_dir = user_dir / "tools"
            _write_external_tool_script(
                tools_dir, "slow_tool", sleep_seconds=2.0)

            result = discover_external_tools(
                user_dir=user_dir,
                runner_command=_python_runner_command(),
                runner_status=_python_runner_status(),
                describe_timeout=0.5,
                cache_enabled=False,
            )

            self.assertEqual(len(result.loaded), 0)
            self.assertEqual(len(result.broken), 1)
            self.assertIn("timed out", result.broken[0].error or "")

    def test_invalid_describe_json_marks_tool_broken(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            user_dir = Path(temp_dir)
            tools_dir = user_dir / "tools"
            _write_external_tool_script(
                tools_dir, "bad_tool", invalid_json=True)

            result = discover_external_tools(
                user_dir=user_dir,
                runner_command=_python_runner_command(),
                runner_status=_python_runner_status(),
                describe_timeout=5.0,
                cache_enabled=False,
            )

            self.assertEqual(len(result.loaded), 0)
            self.assertEqual(len(result.broken), 1)
            self.assertIn("did not emit valid JSON",
                          result.broken[0].error or "")

    def test_missing_runner_disables_external_tools_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            user_dir = Path(temp_dir)
            tools_dir = user_dir / "tools"
            _write_external_tool_script(tools_dir, "echo_tool")

            unavailable = RunnerStatus(
                name="uv",
                available=False,
                executable=None,
                message="uv was not found on PATH.",
            )
            result = discover_external_tools(
                user_dir=user_dir,
                runner_command=_python_runner_command(),
                runner_status=unavailable,
                describe_timeout=5.0,
            )

            self.assertFalse(result.runner_available)
            self.assertEqual(len(result.loaded), 0)
            self.assertEqual(len(result.broken), 1)
            self.assertIn("uv was not found", result.broken[0].error or "")

    def test_disabled_directory_listed_but_not_registered(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            user_dir = Path(temp_dir)
            tools_dir = user_dir / "tools"
            disabled_dir = tools_dir / "disabled"
            _write_external_tool_script(tools_dir, "echo_tool")
            _write_external_tool_script(disabled_dir, "shelved_tool")

            result = discover_external_tools(
                user_dir=user_dir,
                runner_command=_python_runner_command(),
                runner_status=_python_runner_status(),
                describe_timeout=5.0,
            )

            loaded_names = [entry.manifest.name for entry in result.loaded]
            disabled_paths = [str(entry.script_path)
                              for entry in result.disabled]

            self.assertEqual(loaded_names, ["echo_tool"])
            self.assertEqual(len(result.disabled), 1)
            self.assertTrue(any(path.endswith("shelved_tool.py")
                            for path in disabled_paths))


class ExternalToolHandlerTests(unittest.TestCase):
    def test_invoke_returns_stdout_text(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            user_dir = Path(temp_dir)
            tools_dir = user_dir / "tools"
            script = _write_external_tool_script(tools_dir, "echo_tool")

            handler = ExternalToolHandler(
                script,
                runner_command=_python_runner_command(),
                invoke_timeout=10.0,
            )
            result = handler(text="hello")

        self.assertEqual(result.strip(), "echo:hello")

    def test_invoke_timeout_returns_clear_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            user_dir = Path(temp_dir)
            tools_dir = user_dir / "tools"
            script = _write_external_tool_script(
                tools_dir, "slow_tool", sleep_seconds=3.0
            )

            handler = ExternalToolHandler(
                script,
                runner_command=_python_runner_command(),
                invoke_timeout=0.5,
            )
            start = time.monotonic()
            result = handler(text="hello")
            elapsed = time.monotonic() - start

        self.assertIn("exceeded its", result)
        self.assertIn("timeout", result)
        self.assertLess(elapsed, 5.0)


class ToolRegistryCompositionTests(unittest.TestCase):
    def test_builtin_wins_on_collision_and_collisions_are_reported(self) -> None:
        config = AppConfig()
        external = ToolSpec(
            name="list_files",
            description="Should NOT replace the built-in",
            parameters={"type": "object", "properties": {}},
            handler=lambda **_: "external",
        )
        registry = create_default_tool_registry(
            config, external_specs=[external])

        self.assertEqual(registry.origin("list_files"), BUILTIN_ORIGIN)
        self.assertNotEqual(registry.execute("list_files", {}), "external")
        self.assertEqual(len(registry.collisions()), 1)
        self.assertEqual(registry.collisions()[0].name, "list_files")

    def test_builtin_tools_can_be_disabled_while_external_tools_register(self) -> None:
        config = AppConfig(builtin_tools_enabled=False)
        external = ToolSpec(
            name="echo_tool",
            description="Echo tool",
            parameters={"type": "object", "properties": {}},
            handler=lambda **_: "external",
        )
        registry = create_default_tool_registry(
            config, external_specs=[external])

        self.assertEqual(registry.names_by_origin(BUILTIN_ORIGIN), [])
        self.assertEqual(registry.names_by_origin(
            EXTERNAL_ORIGIN), ["echo_tool"])
        self.assertEqual(registry.execute("echo_tool", {}), "external")

    def test_disabled_builtin_name_can_be_used_by_external_tool(self) -> None:
        config = AppConfig(builtin_tools_enabled=False)
        external = ToolSpec(
            name="list_files",
            description="External replacement",
            parameters={"type": "object", "properties": {}},
            handler=lambda **_: "external",
        )
        registry = create_default_tool_registry(
            config, external_specs=[external])

        self.assertEqual(registry.origin("list_files"), EXTERNAL_ORIGIN)
        self.assertEqual(registry.execute("list_files", {}), "external")
        self.assertEqual(registry.collisions(), [])

    def test_external_specs_register_and_track_origin_and_source(self) -> None:
        config = AppConfig()
        handler = lambda **kwargs: f"echo:{kwargs.get('text', '')}"
        handler.script_path = "/tmp/echo_tool.py"  # type: ignore[attr-defined]
        external = ToolSpec(
            name="echo_tool",
            description="Echo tool",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            handler=handler,
        )
        registry = create_default_tool_registry(
            config, external_specs=[external])

        self.assertIn("echo_tool", registry.names())
        self.assertEqual(registry.origin("echo_tool"), EXTERNAL_ORIGIN)
        self.assertEqual(registry.source("echo_tool"), "/tmp/echo_tool.py")
        self.assertEqual(registry.names_by_origin(
            EXTERNAL_ORIGIN), ["echo_tool"])
        self.assertEqual(registry.execute(
            "echo_tool", {"text": "hi"}), "echo:hi")


class UserGlobalContextTests(unittest.TestCase):
    def test_load_full_context_layers_global_and_project(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            user_dir = Path(temp_dir) / "userhome"
            (user_dir / "skills").mkdir(parents=True)
            (user_dir / "AGENTS.md").write_text(
                "Always check the user-global agent file.", encoding="utf-8"
            )
            (user_dir / "skills" / "global_skill.md").write_text(
                "Global skill content.", encoding="utf-8"
            )

            project_dir = Path(temp_dir) / "project"
            project_dir.mkdir()
            (project_dir / "AGENTS.md").write_text(
                "Project-only rule.", encoding="utf-8"
            )

            text, sources = load_full_context(project_dir, user_dir=user_dir)

            scopes = {source.scope for source in sources}
            labels = [source.label for source in sources]

            self.assertEqual(scopes, {GLOBAL_SCOPE, PROJECT_SCOPE})
            self.assertTrue(any(label.startswith("~/.pyagent/")
                            for label in labels))
            self.assertIn("AGENTS.md", labels)
            self.assertIn("Always check the user-global agent file.", text)
            self.assertIn("Project-only rule.", text)
            self.assertIn("User-global instructions", text)
            self.assertIn("Project-specific instructions", text)

    def test_discover_user_global_skips_missing_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            files = discover_user_global_instruction_files(Path(temp_dir))
        self.assertEqual(files, [])

    def test_load_project_context_compatibility_returns_labelled_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            user_dir = Path(temp_dir) / "userhome"
            user_dir.mkdir()
            (user_dir / "AGENTS.md").write_text("global", encoding="utf-8")

            project_dir = Path(temp_dir) / "project"
            project_dir.mkdir()
            (project_dir / "AGENTS.md").write_text("project", encoding="utf-8")

            text, files = load_project_context(project_dir, user_dir=user_dir)

        self.assertIn("global", text)
        self.assertIn("project", text)
        self.assertEqual(len(files), 2)
        self.assertTrue(any(label.startswith("~/.pyagent/")
                        for label in files))


class PackagingTests(unittest.TestCase):
    def test_pyproject_includes_pyagent_subpackages(self) -> None:
        pyproject = Path("pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('include = ["pyagent*"]', pyproject)
        self.assertIn(
            '"pyagent.webui" = ["dist/*", "dist/assets/*"]', pyproject)
        self.assertTrue((Path("pyagent/webui/dist") / "index.html").is_file())
        self.assertTrue(any((Path("pyagent/webui/dist") / "assets").iterdir()))


class ScaffoldTests(unittest.TestCase):
    def test_create_user_tool_writes_compilable_script(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = create_user_tool("demo_tool", user_dir=temp_dir)

            self.assertTrue(path.is_file())
            content = path.read_text(encoding="utf-8")
            self.assertIn("describe", content)
            self.assertIn("invoke", content)
            compile(content, str(path), "exec")

    def test_create_user_tool_refuses_overwrite_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            create_user_tool("demo_tool", user_dir=temp_dir)
            with self.assertRaises(ScaffoldError):
                create_user_tool("demo_tool", user_dir=temp_dir)

    def test_create_user_tool_rejects_invalid_name(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaises(ScaffoldError):
                create_user_tool("9bad-name!", user_dir=temp_dir)


class UiToolsCommandTests(unittest.TestCase):
    def _make_app_with_temp_user_dir(self, temp_dir: str) -> PyAgentApp:
        config = AppConfig(user_dir=temp_dir, user_tools_enabled=True)
        app = PyAgentApp.__new__(PyAgentApp)
        # Skip Textual __init__ entirely; we only exercise pure-Python helpers.
        from pyagent.agent import Agent

        agent = Agent(config=config)
        app.agent = agent
        app.project_context = ""
        app.context_sources = []
        app.project_context_files = []
        app.is_processing = False
        app.debug_visible = False
        app.input_history = []
        app.input_history_index = None
        app.input_history_draft = ""
        return app

    def test_tools_command_lists_builtin_and_external_sections(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            app = self._make_app_with_temp_user_dir(temp_dir)
            notes: list[str] = []
            app._add_system_note = notes.append

            handled = app._handle_slash_command("/tools")

            self.assertTrue(handled)
            self.assertIn("Built-in tools enabled: `True`", notes[-1])
            self.assertIn("User-tools enabled: `True`", notes[-1])
            self.assertIn("Built-in tools:", notes[-1])
            self.assertIn("External tools", notes[-1])

    def test_tools_command_shows_no_builtins_when_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config = AppConfig(
                user_dir=temp_dir,
                user_tools_enabled=True,
                builtin_tools_enabled=False,
            )
            app = PyAgentApp.__new__(PyAgentApp)
            from pyagent.agent import Agent

            app.agent = Agent(config=config)
            notes: list[str] = []
            app._add_system_note = notes.append

            handled = app._handle_slash_command("/tools")

            self.assertTrue(handled)
            self.assertIn("Built-in tools enabled: `False`", notes[-1])
            self.assertIn("Built-in tools:\n- _none_", notes[-1])

    def test_tools_new_creates_script_and_warns_on_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            app = self._make_app_with_temp_user_dir(temp_dir)
            notes: list[str] = []
            app._add_system_note = notes.append

            self.assertTrue(app._handle_slash_command("/tools new my_tool"))
            self.assertIn("Created starter tool", notes[-1])
            self.assertTrue(
                (Path(temp_dir) / "tools" / "my_tool.py").is_file()
            )

            self.assertTrue(app._handle_slash_command("/tools new my_tool"))
            self.assertIn("Could not create tool", notes[-1])

    def test_tools_disable_then_enable_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            tools_dir = Path(temp_dir) / "tools"
            tools_dir.mkdir(parents=True)
            (tools_dir / "echo.py").write_text("# placeholder", encoding="utf-8")

            app = self._make_app_with_temp_user_dir(temp_dir)
            notes: list[str] = []
            app._add_system_note = notes.append

            self.assertTrue(app._handle_slash_command("/tools disable echo"))
            self.assertIn("Moved tool", notes[-1])
            self.assertTrue((tools_dir / "disabled" / "echo.py").is_file())
            self.assertFalse((tools_dir / "echo.py").exists())

            self.assertTrue(app._handle_slash_command("/tools enable echo"))
            self.assertTrue((tools_dir / "echo.py").is_file())
            self.assertFalse((tools_dir / "disabled" / "echo.py").exists())

    def test_tools_open_returns_path_or_friendly_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            tools_dir = Path(temp_dir) / "tools"
            tools_dir.mkdir(parents=True)
            (tools_dir / "echo.py").write_text("# placeholder", encoding="utf-8")

            app = self._make_app_with_temp_user_dir(temp_dir)
            notes: list[str] = []
            app._add_system_note = notes.append

            self.assertTrue(app._handle_slash_command("/tools open echo"))
            self.assertIn("Tool script path", notes[-1])

            self.assertTrue(app._handle_slash_command(
                "/tools open does_not_exist"))
            self.assertIn("No tool named", notes[-1])

    def test_help_text_mentions_new_tool_subcommands(self) -> None:
        app = PyAgentApp()
        text = app._command_help_text()
        self.assertIn("`/tools reload`", text)
        self.assertIn("`/tools new <name>`", text)
        self.assertIn("`/tools enable <name>`", text)
        self.assertIn("`/tools open <name>`", text)


class AgentExternalToolsTests(unittest.TestCase):
    def test_agent_constructor_handles_missing_user_dir_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config = AppConfig(user_dir=temp_dir, user_tools_enabled=True)
            agent = Agent(config=config)

            self.assertEqual(
                agent.tool_registry.names_by_origin(EXTERNAL_ORIGIN), [])
            self.assertGreater(
                len(agent.tool_registry.names_by_origin(BUILTIN_ORIGIN)), 0
            )

    def test_reload_external_tools_picks_up_new_scripts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            config = AppConfig(
                user_dir=temp_dir,
                user_tools_enabled=True,
                tool_runner="python",
            )
            agent = Agent(config=config)
            self.assertEqual(
                agent.tool_registry.names_by_origin(EXTERNAL_ORIGIN), [])

            tools_dir = Path(temp_dir) / "tools"
            _write_external_tool_script(tools_dir, "echo_tool")

            with mock.patch(
                "pyagent.agent.discover_external_tools",
                lambda **kwargs: discover_external_tools(
                    user_dir=kwargs.get("user_dir", temp_dir),
                    runner_command=_python_runner_command(),
                    runner_status=_python_runner_status(),
                    describe_timeout=kwargs.get("describe_timeout", 5.0),
                ),
            ), mock.patch(
                "pyagent.agent.default_runner_command",
                lambda runner=None: _python_runner_command(),
            ):
                discovery = agent.reload_external_tools()

            self.assertIsNotNone(discovery)
            self.assertEqual(
                agent.tool_registry.names_by_origin(
                    EXTERNAL_ORIGIN), ["echo_tool"]
            )


class ExternalToolExtraDirsTests(unittest.TestCase):
    def test_discover_scans_extra_tool_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            user_dir = Path(temp_dir)
            ext_tools = user_dir / "extensions" / "myext" / "tools"
            _write_external_tool_script(ext_tools, "ext_tool")
            result = discover_external_tools(
                user_dir=user_dir,
                runner_command=_python_runner_command(),
                runner_status=_python_runner_status(),
                describe_timeout=5.0,
                extra_tool_dirs=[ext_tools],
            )
            self.assertEqual(len(result.loaded), 1)
            self.assertEqual(result.loaded[0].manifest.name, "ext_tool")

    def test_discover_ignores_extra_dir_when_not_passed(self) -> None:
        # Same files, but no extra_tool_dirs -> not discovered (hidden).
        with tempfile.TemporaryDirectory() as temp_dir:
            user_dir = Path(temp_dir)
            ext_tools = user_dir / "extensions" / "myext" / "tools"
            _write_external_tool_script(ext_tools, "ext_tool")
            result = discover_external_tools(
                user_dir=user_dir,
                runner_command=_python_runner_command(),
                runner_status=_python_runner_status(),
                describe_timeout=5.0,
            )
            self.assertEqual(len(result.loaded), 0)


class ExtensionColocationTests(unittest.TestCase):
    """Colocated extension scripts/skills/tools + load-gated discovery."""

    def _make_ext_package(self, user_dir: Path, name: str) -> Path:
        pkg = user_dir / "extensions" / name
        pkg.mkdir(parents=True, exist_ok=True)
        (pkg / "__init__.py").write_text(
            "def register(bus, name):\n"
            "    @bus.on('turn_start')\n"
            "    def h(payload, ctx): pass\n",
            encoding="utf-8",
        )
        _write_external_tool_script(pkg / "tools", "ext_only_tool")
        skills = pkg / "skills"
        skills.mkdir(parents=True, exist_ok=True)
        (skills / "ext_skill.md").write_text("EXT SKILL TEXT")
        return pkg

    def _patch_discover(self, user_dir: Path):
        def _disc(**kwargs):
            return discover_external_tools(
                user_dir=kwargs.get("user_dir", user_dir),
                runner_command=_python_runner_command(),
                runner_status=_python_runner_status(),
                describe_timeout=kwargs.get("describe_timeout", 5.0),
                extra_tool_dirs=kwargs.get("extra_tool_dirs") or [],
            )
        return _disc

    def test_tool_and_skill_hidden_until_extension_loaded(self) -> None:
        from pyagent.extensions.manager import handle_extension_command
        from pyagent.project_context import list_available_skills

        with tempfile.TemporaryDirectory() as tmp:
            user_dir = Path(tmp)
            self._make_ext_package(user_dir, "myext")
            config = AppConfig(
                user_dir=tmp, user_tools_enabled=True, tool_runner="python")
            agent = Agent(config=config)

            # Before loading: tool not registered, skill not in normal skill discovery.
            self.assertNotIn("ext_only_tool", agent.tool_registry.names())
            skill_labels = {
                skill.label for skill in list_available_skills(tmp, user_dir=config.user_dir)
            }
            self.assertNotIn("ext_skill.md", skill_labels)

            with mock.patch("pyagent.agent.discover_external_tools", self._patch_discover(user_dir)), \
                    mock.patch("pyagent.agent.default_runner_command", lambda runner=None: _python_runner_command()):
                agent.load_extensions(start_session=False)
                self.assertIn("myext", agent.bus.loaded_extensions())
                self.assertIn("ext_only_tool", agent.tool_registry.names())

                # Unloading hides the tool again.
                handle_extension_command(agent, ["unload", "myext"])
                self.assertNotIn("myext", agent.bus.loaded_extensions())
                self.assertNotIn("ext_only_tool", agent.tool_registry.names())

    def test_colocated_skill_resolves_and_is_hidden_from_list_skills(self) -> None:
        from pyagent.project_context import list_available_skills

        with tempfile.TemporaryDirectory() as tmp:
            user_dir = Path(tmp)
            self._make_ext_package(user_dir, "myext")
            config = AppConfig(user_dir=tmp, tools_enabled=True)
            agent = Agent(
                config=config, tool_registry=create_default_tool_registry(config))
            # Colocated skill is never listed by normal skill discovery.
            skill_labels = {
                skill.label for skill in list_available_skills(tmp, user_dir=config.user_dir)
            }
            self.assertNotIn("ext_skill.md", skill_labels)
            # But resolves when the owning extension declares it.
            agent._this_skills = {"myext/ext_skill"}
            text = collect_skill_text(agent)
            self.assertIn("EXT SKILL TEXT", text)

    def test_colocated_skill_not_resolved_when_extension_name_differs(self) -> None:
        # A skill entry for a different extension must not resolve against
        # myext's colocated skill dir.
        with tempfile.TemporaryDirectory() as tmp:
            user_dir = Path(tmp)
            self._make_ext_package(user_dir, "myext")
            config = AppConfig(user_dir=tmp, tools_enabled=True)
            agent = Agent(
                config=config, tool_registry=create_default_tool_registry(config))
            agent._this_skills = {"other/ext_skill"}
            self.assertEqual(collect_skill_text(agent), "")


def demo() -> None:
    agent = Agent(model="llama3.1")
    prompt = (
        "Please create a file named 'test_agent_demo.txt' with the text "
        "'Hello from the Python Agent!', then read it back to verify."
    )
    print(f"Prompt: {prompt}\n")

    for event in agent.run(prompt):
        event_type = event.get("type")
        if event_type == "content_delta":
            print(event["delta"], end="", flush=True)
        elif event_type in {"tool_call", "tool_result", "error"}:
            print(f"\n[{event_type}] {event}\n")


class ModelProfileCompatibilityTests(unittest.TestCase):
    def test_profile_from_dict_accepts_legacy_http_kwargs_alias(self) -> None:
        payload = {
            "default_profile": "legacy",
            "profiles": {
                "legacy": {
                    "provider": "openai",
                    "model": "gpt-test",
                    "base_url": "https://example.invalid/v1",
                    "http_kwargs": {"verify": False},
                }
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "profiles.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            store = load_profile_store(str(path))

        self.assertEqual(store.get("legacy").httpx_kwargs, {"verify": False})

    def test_profile_from_dict_prefers_httpx_kwargs_over_legacy_alias(self) -> None:
        payload = {
            "default_profile": "legacy",
            "profiles": {
                "legacy": {
                    "provider": "openai",
                    "model": "gpt-test",
                    "base_url": "https://example.invalid/v1",
                    "http_kwargs": {"verify": False},
                    "httpx_kwargs": {"verify": True},
                }
            },
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "profiles.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            store = load_profile_store(str(path))

        self.assertEqual(store.get("legacy").httpx_kwargs, {"verify": True})


class OpenAICompatibleClientHttpTests(unittest.TestCase):
    def test_openai_client_does_not_build_httpx_client_without_kwargs(self) -> None:
        profile = ModelProfile(
            name="test",
            provider="openai",
            model="gpt-test",
            base_url="https://example.invalid/v1",
        )
        client = OpenAICompatibleClient(profile)
        fake_sdk_client = FakeOpenAIClient()

        with mock.patch("pyagent.llm_client.httpx.Client") as mock_httpx_client:
            client._client_factory = mock.Mock(return_value=fake_sdk_client)
            built = client._get_client()

        self.assertIs(built, fake_sdk_client)
        self.assertIsNone(client._http_client)
        mock_httpx_client.assert_not_called()
        client._client_factory.assert_called_once_with(
            api_key="",
            base_url="https://example.invalid/v1",
            default_headers=None,
            timeout=300.0,
            max_retries=2,
        )

    def test_openai_client_builds_httpx_client_when_kwargs_are_present(self) -> None:
        profile = ModelProfile(
            name="test",
            provider="openai",
            model="gpt-test",
            base_url="https://example.invalid/v1",
            httpx_kwargs={"verify": False},
        )
        client = OpenAICompatibleClient(profile)
        fake_sdk_client = FakeOpenAIClient()
        fake_http_client = mock.Mock()

        with mock.patch("pyagent.llm_client.httpx.Client", return_value=fake_http_client) as mock_httpx_client:
            client._client_factory = mock.Mock(return_value=fake_sdk_client)
            built = client._get_client()

        self.assertIs(built, fake_sdk_client)
        self.assertIs(client._http_client, fake_http_client)
        mock_httpx_client.assert_called_once_with(verify=False)
        client._client_factory.assert_called_once_with(
            api_key="",
            base_url="https://example.invalid/v1",
            default_headers=None,
            timeout=300.0,
            max_retries=2,
            http_client=fake_http_client,
        )


class _FakeUrlOpenResponse:
    def __init__(self, body: str):
        self._body = body.encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        return False


class _FakeStreamingResponse:
    def __init__(self, body: str):
        self._lines = body.encode("utf-8").splitlines(keepends=True)
        self.closed = False

    def __iter__(self):
        return iter(self._lines)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.closed = True
        return False


class ClientTests(unittest.TestCase):
    def test_health_returns_status_payload(self) -> None:
        from pyagent.client import PyAgentClient

        with mock.patch(
            "pyagent.client.request.urlopen",
            return_value=_FakeUrlOpenResponse('{"status": "ok"}'),
        ) as mock_urlopen:
            client = PyAgentClient("http://127.0.0.1:8000/")

            response = client.health()

        self.assertEqual(response, {"status": "ok"})
        req = mock_urlopen.call_args.args[0]
        self.assertEqual(req.full_url, "http://127.0.0.1:8000/health")
        self.assertEqual(req.get_method(), "GET")

    def test_is_healthy_returns_false_when_server_fails(self) -> None:
        from pyagent.client import PyAgentClient

        with mock.patch(
            "pyagent.client.request.urlopen",
            side_effect=error.URLError("connection refused"),
        ):
            client = PyAgentClient()
            self.assertFalse(client.is_healthy())

    def test_run_returns_typed_response(self) -> None:
        from pyagent.client import PyAgentClient, RunResponse

        payload = json.dumps(
            {
                "response": "Hello World!",
                "profile": "p1",
                "provider": "ollama",
                "model": "m1",
                "messages": [],
                "context_files": ["AGENTS.md"],
            }
        )
        with mock.patch(
            "pyagent.client.request.urlopen",
            return_value=_FakeUrlOpenResponse(payload),
        ) as mock_urlopen:
            client = PyAgentClient(
                "http://127.0.0.1:8000",
                headers={"X-Test": "yes", "authorization": "Bearer other"},
                api_key="server-secret",
            )

            response = client.run(
                "Hi",
                profile="p1",
                model="m1",
                cwd="/tmp",
                skills=["foo.md"],
            )

        self.assertEqual(
            response,
            RunResponse(
                response="Hello World!",
                profile="p1",
                provider="ollama",
                model="m1",
                messages=[],
                context_files=["AGENTS.md"],
            ),
        )
        req = mock_urlopen.call_args.args[0]
        self.assertEqual(req.full_url, "http://127.0.0.1:8000/run")
        self.assertEqual(req.get_method(), "POST")
        self.assertEqual(req.headers["Content-type"], "application/json")
        self.assertEqual(req.headers["X-test"], "yes")
        self.assertEqual(req.headers["Authorization"], "Bearer server-secret")
        self.assertEqual(
            json.loads(req.data.decode("utf-8")),
            {
                "message": "Hi",
                "messages": [],
                "profile": "p1",
                "model": "m1",
                "cwd": "/tmp",
                "skills": ["foo.md"],
            },
        )

    def test_multipart_requests_include_api_key(self) -> None:
        from pyagent.client import PyAgentClient

        with tempfile.TemporaryDirectory() as td:
            upload = Path(td) / "tool.py"
            upload.write_text("print('tool')\n", encoding="utf-8")
            with mock.patch(
                "pyagent.client.request.urlopen",
                return_value=_FakeUrlOpenResponse('{"label": "tool.py"}'),
            ) as mock_urlopen:
                client = PyAgentClient(
                    "http://127.0.0.1:8000", api_key="server-secret")
                client.install_tool(file_path=upload, name="tool.py")

        req = mock_urlopen.call_args.args[0]
        self.assertEqual(req.headers["Authorization"], "Bearer server-secret")
        self.assertIn("multipart/form-data", req.headers["Content-type"])

    def test_mcp_auth_is_explicitly_sent_by_all_run_helpers(self) -> None:
        from pyagent.client import PyAgentClient

        auth = {"unifi": {"headers": {"Authorization": "Bearer user-token"}}}
        run_payload = json.dumps({
            "response": "ok", "profile": "p", "provider": "ollama",
            "model": "m", "messages": [], "context_files": [],
        })
        agent_payload = json.dumps({
            "response": "ok", "profile": "p", "provider": "ollama",
            "model": "m", "messages": [], "context_files": [],
            "agent": "reviewer", "revision": 1,
        })
        stream_body = 'event: done\ndata: {"type":"done"}\n\n'

        def request_body(mock_urlopen):
            return json.loads(mock_urlopen.call_args.args[0].data.decode("utf-8"))

        with mock.patch("pyagent.client.request.urlopen",
                        return_value=_FakeUrlOpenResponse(run_payload)) as urlopen:
            PyAgentClient().run("Hi", mcp_auth=auth)
        self.assertEqual(request_body(urlopen)["mcp_auth"], auth)

        with mock.patch("pyagent.client.request.urlopen",
                        return_value=_FakeStreamingResponse(stream_body)) as urlopen:
            list(PyAgentClient().stream_run("Hi", mcp_auth=auth))
        self.assertEqual(request_body(urlopen)["mcp_auth"], auth)

        with mock.patch("pyagent.client.request.urlopen",
                        return_value=_FakeUrlOpenResponse(agent_payload)) as urlopen:
            PyAgentClient().run_agent("reviewer", "Hi", mcp_auth=auth)
        self.assertEqual(request_body(urlopen)["mcp_auth"], auth)

        with mock.patch("pyagent.client.request.urlopen",
                        return_value=_FakeStreamingResponse(stream_body)) as urlopen:
            list(PyAgentClient().stream_agent("reviewer", "Hi", mcp_auth=auth))
        self.assertEqual(request_body(urlopen)["mcp_auth"], auth)

        with mock.patch("pyagent.client.request.urlopen",
                        return_value=_FakeUrlOpenResponse('{"valid": true}')) as urlopen:
            PyAgentClient().validate_agent("reviewer", mcp_auth=auth)
        self.assertEqual(request_body(urlopen)["mcp_auth"], auth)

    def test_stream_run_parses_sse_and_closes_response(self) -> None:
        from pyagent.client import PyAgentClient

        body = (
            'id: 1\nevent: start\ndata: {"type":"start","run_id":"r1"}\n\n'
            ': heartbeat\n\n'
            'id: 2\nevent: content_delta\n'
            'data: {"type":"content_delta",\n'
            'data: "delta":"héllo\\nworld"}\n\n'
            'id: 3\nevent: error\n'
            'data: {"type":"error","message":"boom"}'
        )
        fake_response = _FakeStreamingResponse(body)
        with mock.patch(
            "pyagent.client.request.urlopen", return_value=fake_response
        ) as mock_urlopen:
            client = PyAgentClient(
                "http://127.0.0.1:8000", api_key="server-secret")
            events = list(
                client.stream_run(
                    "Hi",
                    profile="p1",
                    skills=["review.md"],
                    include_debug=True,
                )
            )

        self.assertEqual(
            [event["type"] for event in events],
            ["start", "content_delta", "error"],
        )
        self.assertEqual(events[1]["sequence"], 2)
        self.assertEqual(events[1]["delta"], "héllo\nworld")
        self.assertEqual(events[-1]["message"], "boom")
        self.assertTrue(fake_response.closed)
        req = mock_urlopen.call_args.args[0]
        self.assertEqual(
            req.full_url,
            "http://127.0.0.1:8000/run/stream?include_debug=true",
        )
        self.assertEqual(req.get_method(), "POST")
        self.assertEqual(req.headers["Accept"], "text/event-stream")
        self.assertEqual(req.headers["Content-type"], "application/json")
        self.assertEqual(req.headers["Authorization"], "Bearer server-secret")
        self.assertEqual(
            json.loads(req.data.decode("utf-8")),
            {
                "message": "Hi",
                "messages": [],
                "profile": "p1",
                "model": None,
                "cwd": None,
                "skills": ["review.md"],
            },
        )

    def test_stream_iterator_closes_response_when_stopped_early(self) -> None:
        from pyagent.client import PyAgentClient

        fake_response = _FakeStreamingResponse(
            'event: start\ndata: {"type":"start"}\n\n'
            'event: done\ndata: {"type":"done"}\n\n'
        )
        with mock.patch(
            "pyagent.client.request.urlopen", return_value=fake_response
        ):
            events = PyAgentClient().stream_run("Hi")
            self.assertEqual(next(events)["type"], "start")
            events.close()

        self.assertTrue(fake_response.closed)

    def test_stream_run_raises_clear_pre_stream_http_error(self) -> None:
        from pyagent.client import PyAgentClient, PyAgentClientError

        http_error = error.HTTPError(
            url="http://127.0.0.1:8000/run/stream",
            code=400,
            msg="Bad Request",
            hdrs=None,
            fp=None,
        )
        http_error.read = lambda: b'{"detail": "Unknown profile"}'
        with mock.patch(
            "pyagent.client.request.urlopen", side_effect=http_error
        ):
            events = PyAgentClient().stream_run("Hi")
            with self.assertRaises(PyAgentClientError) as cm:
                next(events)

        self.assertIn("HTTP 400", str(cm.exception))
        self.assertIn("Unknown profile", str(cm.exception))

    def test_run_raises_clear_error_for_http_error_detail(self) -> None:
        from pyagent.client import PyAgentClient, PyAgentClientError

        http_error = error.HTTPError(
            url="http://127.0.0.1:8000/run",
            code=400,
            msg="Bad Request",
            hdrs=None,
            fp=None,
        )
        http_error.read = lambda: b'{"detail": "Unknown skill: nope.md"}'
        with mock.patch(
            "pyagent.client.request.urlopen",
            side_effect=http_error,
        ):
            client = PyAgentClient()
            with self.assertRaises(PyAgentClientError) as cm:
                client.run("Hi")

        self.assertIn("HTTP 400", str(cm.exception))
        self.assertIn("Unknown skill: nope.md", str(cm.exception))

    def test_run_raises_clear_error_for_non_json_http_error(self) -> None:
        from pyagent.client import PyAgentClient, PyAgentClientError

        http_error = error.HTTPError(
            url="http://127.0.0.1:8000/run",
            code=500,
            msg="Server Error",
            hdrs=None,
            fp=None,
        )
        http_error.read = lambda: b"kaboom"
        with mock.patch(
            "pyagent.client.request.urlopen",
            side_effect=http_error,
        ):
            client = PyAgentClient()
            with self.assertRaises(PyAgentClientError) as cm:
                client.run("Hi")

        self.assertIn("HTTP 500", str(cm.exception))
        self.assertIn("kaboom", str(cm.exception))

    def test_run_raises_clear_error_for_connection_failure(self) -> None:
        from pyagent.client import PyAgentClient, PyAgentClientError

        with mock.patch(
            "pyagent.client.request.urlopen",
            side_effect=error.URLError("connection refused"),
        ):
            client = PyAgentClient()
            with self.assertRaises(PyAgentClientError) as cm:
                client.run("Hi")

        self.assertIn("Could not connect to PyAgent server", str(cm.exception))

    def test_run_raises_clear_error_for_timeout(self) -> None:
        from pyagent.client import PyAgentClient, PyAgentClientError

        with mock.patch(
            "pyagent.client.request.urlopen",
            side_effect=error.URLError(socket.timeout("timed out")),
        ):
            client = PyAgentClient()
            with self.assertRaises(PyAgentClientError) as cm:
                client.run("Hi")

        self.assertIn("Timed out", str(cm.exception))

    def test_run_raises_clear_error_for_invalid_json_response(self) -> None:
        from pyagent.client import PyAgentClient, PyAgentClientError

        with mock.patch(
            "pyagent.client.request.urlopen",
            return_value=_FakeUrlOpenResponse("not-json"),
        ):
            client = PyAgentClient()
            with self.assertRaises(PyAgentClientError) as cm:
                client.run("Hi")

        self.assertIn("invalid JSON", str(cm.exception))

    def test_run_raises_clear_error_when_required_field_missing(self) -> None:
        from pyagent.client import PyAgentClient, PyAgentClientError

        with mock.patch(
            "pyagent.client.request.urlopen",
            return_value=_FakeUrlOpenResponse('{"profile": "p1"}'),
        ):
            client = PyAgentClient()
            with self.assertRaises(PyAgentClientError) as cm:
                client.run("Hi")

        self.assertIn("missing required field", str(cm.exception))


class SessionLoggerEventTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.mkdtemp()

    def tearDown(self) -> None:
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def _load_lines(self, logger: SessionLogger) -> list[dict]:
        logger.close()
        with open(logger.path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    def test_log_event_records_extension_event(self) -> None:
        logger = SessionLogger(log_dir=self.tmpdir)
        logger.log_event("tool_call", "audit", {
                         "name": "bash"}, {"blocked": True})
        lines = self._load_lines(logger)
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]["severityText"], "DEBUG")
        self.assertEqual(lines[0]["body"],
                         "Extension event: tool_call (audit)")
        self.assertEqual(lines[0]["attributes"]["event"], "tool_call")
        self.assertEqual(lines[0]["attributes"]["extension"], "audit")
        self.assertEqual(lines[0]["attributes"]["payload"], {"name": "bash"})
        self.assertEqual(lines[0]["attributes"]["result"], {"blocked": True})

    def test_log_event_without_extension(self) -> None:
        logger = SessionLogger(log_dir=self.tmpdir)
        logger.log_event("agent_start", None, {})
        lines = self._load_lines(logger)
        self.assertNotIn("extension", lines[0]["attributes"])
        self.assertEqual(lines[0]["body"], "Extension event: agent_start")

    def test_log_extension_skills_records_keys(self) -> None:
        logger = SessionLogger(log_dir=self.tmpdir)
        logger.log_extension_skills(["foo", "bar"], 1234)
        lines = self._load_lines(logger)
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]["attributes"]
                         ["event_type"], "extension_skills_loaded")
        self.assertEqual(lines[0]["attributes"]["keys"], ["foo", "bar"])
        self.assertEqual(lines[0]["attributes"]["text_chars"], 1234)

    def test_log_turn_body_includes_tool_names(self) -> None:
        logger = SessionLogger(log_dir=self.tmpdir)
        output = [
            {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "bash"}},
                {"function": {"name": "search_text"}},
            ]},
            {"role": "tool", "name": "bash", "content": "ok"},
        ]
        logger.log_turn(1, [], output)
        lines = self._load_lines(logger)
        self.assertIn("bash", lines[0]["body"])
        self.assertIn("search_text", lines[0]["body"])

    def test_log_turn_body_without_tools(self) -> None:
        logger = SessionLogger(log_dir=self.tmpdir)
        logger.log_turn(1, [], [{"role": "assistant", "content": "hi"}])
        lines = self._load_lines(logger)
        self.assertNotIn(" — ", lines[0]["body"])

    def test_log_skill_load_records_event(self) -> None:
        logger = SessionLogger(log_dir=self.tmpdir)
        logger.log_skill_load("python")
        lines = self._load_lines(logger)
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]["body"], "Skill loaded: python")
        self.assertEqual(lines[0]["attributes"]["event_type"], "skill_load")
        self.assertEqual(lines[0]["attributes"]["skill_id"], "python")

    def test_log_skill_unload_records_event(self) -> None:
        logger = SessionLogger(log_dir=self.tmpdir)
        logger.log_skill_unload("python")
        lines = self._load_lines(logger)
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]["body"], "Skill unloaded: python")
        self.assertEqual(lines[0]["attributes"]["event_type"], "skill_unload")
        self.assertEqual(lines[0]["attributes"]["skill_id"], "python")


class EventBusLoggingTests(unittest.TestCase):
    def test_emit_logs_event_to_logger(self) -> None:
        calls: list[tuple[str, str | None, dict, Any]] = []

        class CaptureLog:
            def log_event(self, event: str, extension: str | None, payload: dict, result: Any = None) -> None:
                calls.append((event, extension, dict(payload), result))

        bus = EventBus(CaptureLog())
        ctx = Ctx(add_skill=lambda _k: None, log=CaptureLog())

        @bus.on("tool_call", extension="sg")
        def gate(payload: dict, ctx: Ctx) -> dict:
            return {"blocked": True}

        out = bus.emit("tool_call", {"name": "bash"}, ctx)
        self.assertTrue(out.get("blocked"))
        self.assertEqual(len(calls), 1)
        event, ext, payload, result = calls[0]
        self.assertEqual(event, "tool_call")
        self.assertEqual(ext, "sg")
        self.assertEqual(payload, {"name": "bash"})
        self.assertEqual(result, {"blocked": True})

    def test_emit_without_handlers_logs_event(self) -> None:
        calls: list[tuple[str, str | None, Any, Any]] = []

        class CaptureLog:
            def log_event(self, event: str, extension: str | None, payload: dict, result: Any = None) -> None:
                calls.append((event, extension, payload, result))

        bus = EventBus(CaptureLog())
        ctx = Ctx(add_skill=lambda _k: None, log=CaptureLog())
        out = bus.emit("no_handlers", {"a": 1}, ctx)
        self.assertEqual(out, {"a": 1})
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "no_handlers")
        self.assertIsNone(calls[0][1])

    def test_noop_log_event_does_nothing(self) -> None:
        log = NoOpLog()
        log.log_event("x", "y", {})
        log.log_extension_skills(["x"], 1)
        # No assertion needed: reaching this line means no exception was raised.


# --- extension system: event bus, loader, skill injection, loop wiring ---
# (consolidated from test_extensions.py)
class TestEventBus(unittest.TestCase):
    def setUp(self) -> None:
        self.log = NoOpLog()
        self.bus = EventBus(self.log)
        self.ctx = Ctx(add_skill=lambda _k: None, log=self.log)

    def test_emit_no_handlers_returns_payload_unchanged(self) -> None:
        out = self.bus.emit("nothing", {"a": 1}, self.ctx)
        self.assertEqual(out, {"a": 1})

    def test_returned_dict_merges_into_payload(self) -> None:
        @self.bus.on("tool_call", extension="sg")
        def h(payload, ctx):
            return {"blocked": True, "reason": "no"}

        out = self.bus.emit(
            "tool_call", {"name": "bash", "input": {}}, self.ctx)
        self.assertTrue(out["blocked"])
        self.assertEqual(out["reason"], "no")

    def test_in_place_mutation_visible_to_next_handler(self) -> None:
        @self.bus.on("e", extension="a")
        def a(payload, ctx):
            payload["touched"] = True

        @self.bus.on("e", extension="b")
        def b(payload, ctx):
            return {"seen_b": True}

        out = self.bus.emit("e", {}, self.ctx)
        self.assertTrue(out["touched"])
        self.assertTrue(out["seen_b"])

    def test_handlers_run_in_load_order(self) -> None:
        order: list[str] = []

        @self.bus.on("e", extension="a")
        def a(payload, ctx):
            order.append("a")
            return {"val": "A"}

        @self.bus.on("e", extension="b")
        def b(payload, ctx):
            order.append("b")
            return {"val": payload["val"] + "+B"}

        out = self.bus.emit("e", {}, self.ctx)
        self.assertEqual(order, ["a", "b"])
        self.assertEqual(out["val"], "A+B")

    def test_veto_first_wins_short_circuits(self) -> None:
        ran: list[str] = []

        @self.bus.on("tool_call", extension="a")
        def a(payload, ctx):
            ran.append("a")
            return {"blocked": True, "reason": "no"}

        @self.bus.on("tool_call", extension="b")
        def b(payload, ctx):
            ran.append("b")
            return {"blocked": False}

        out = self.bus.emit("tool_call", {"name": "x"}, self.ctx)
        self.assertEqual(ran, ["a"])
        self.assertTrue(out["blocked"])

    def test_non_veto_last_writer_wins(self) -> None:
        @self.bus.on("before_agent_start", extension="a")
        def a(payload, ctx):
            return {"system_prompt": "A"}

        @self.bus.on("before_agent_start", extension="b")
        def b(payload, ctx):
            return {"system_prompt": "B"}

        out = self.bus.emit("before_agent_start", {}, self.ctx)
        self.assertEqual(out["system_prompt"], "B")

    def test_handler_exception_is_isolated(self) -> None:
        @self.bus.on("e", extension="boom")
        def boom(payload, ctx):
            raise RuntimeError("kaboom")

        @self.bus.on("e", extension="after")
        def after(payload, ctx):
            return {"ran_after": True}

        out = self.bus.emit("e", {"keep": 1}, self.ctx)
        self.assertTrue(out["ran_after"])
        self.assertEqual(out["keep"], 1)

    def test_scoped_view_auto_tags_and_off_extension(self) -> None:
        sb = self.bus.scoped("ext")

        @sb.on("e")
        def h(payload, ctx):
            return {"v": 1}

        self.bus.emit("e", {}, self.ctx)
        self.assertIn("ext", self.bus.loaded_extensions())
        self.bus.off_extension("ext")
        self.assertEqual(self.bus.loaded_extensions(), [])

    def test_clear_removes_all(self) -> None:
        self.bus.on("e", lambda p, c: None, extension="x")
        self.bus.clear()
        self.assertEqual(self.bus.loaded_extensions(), [])

    def test_ctx_extension_set_per_handler(self) -> None:
        seen: list[str] = []

        @self.bus.on("e", extension="alpha")
        def a(payload, ctx):
            seen.append(ctx.extension)

        @self.bus.on("e", extension="beta")
        def b(payload, ctx):
            seen.append(ctx.extension)

        self.bus.emit("e", {}, self.ctx)
        self.assertEqual(seen, ["alpha", "beta"])

    def test_async_handler_return_is_ignored(self) -> None:
        # Synchronous-only contract: a coroutine return is not a dict, so it
        # is treated as a no-op pass-through (not executed).
        @self.bus.on("e", extension="x")
        async def h(payload, ctx):
            return {"v": 1}

        out = self.bus.emit("e", {}, self.ctx)
        self.assertEqual(out, {})


# --- Ctx / add_skill ---


class TestCtx(unittest.TestCase):
    def test_add_skill_calls_callback(self) -> None:
        added: list[str] = []
        ctx = Ctx(add_skill=added.append, log=NoOpLog())
        ctx.add_skill("compaction")
        self.assertEqual(added, ["compaction"])


# --- loader ---


def _write_ext(ext_dir: Path, name: str, body: str) -> None:
    pkg = ext_dir / name
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text(body)


class TestLoader(unittest.TestCase):
    def test_discover_packages_and_single_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ext_dir = Path(tmp) / "extensions"
            ext_dir.mkdir()
            _write_ext(ext_dir, "pkg", "def register(b, n): pass\n")
            (ext_dir / "single.py").write_text("def register(b, n): pass\n")
            (ext_dir / "ignore.txt").write_text("nope")
            self.assertEqual(_discover(ext_dir), ["pkg", "single"])

    def test_load_all_imports_and_registers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ext_dir = Path(tmp) / "extensions"
            ext_dir.mkdir()
            _write_ext(ext_dir, "greet", textwrap.dedent("""
                def register(bus, name):
                    @bus.on('tool_call')
                    def h(payload, ctx):
                        return {'blocked': True, 'reason': name}
            """))
            log = NoOpLog()
            bus = EventBus(log)
            loaded, failed = load_all(bus, ext_dir, log)
            self.assertEqual(loaded, ["greet"])
            self.assertEqual(failed, [])
            ctx = Ctx(add_skill=lambda _k: None, log=log)
            out = bus.emit("tool_call", {"name": "x", "input": {}}, ctx)
            self.assertTrue(out["blocked"])
            self.assertEqual(out["reason"], "greet")

    def test_missing_register_factory_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ext_dir = Path(tmp) / "extensions"
            ext_dir.mkdir()
            _write_ext(ext_dir, "bad", "X = 1\n")
            log = NoOpLog()
            bus = EventBus(log)
            loaded, failed = load_all(bus, ext_dir, log)
            self.assertEqual(loaded, [])
            self.assertEqual(len(failed), 1)
            self.assertEqual(failed[0][0], "bad")
            self.assertIn("register", failed[0][1])

    def test_broken_extension_does_not_block_others(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ext_dir = Path(tmp) / "extensions"
            ext_dir.mkdir()
            _write_ext(ext_dir, "good", "def register(b, n): pass\n")
            _write_ext(ext_dir, "bad",
                       "def register(b, n): raise RuntimeError('boom')\n")
            log = NoOpLog()
            bus = EventBus(log)
            loaded, failed = load_all(bus, ext_dir, log)
            self.assertIn("good", loaded)
            self.assertIn("bad", [n for n, _ in failed])

    def test_load_one_then_unload_one(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ext_dir = Path(tmp) / "extensions"
            ext_dir.mkdir()
            _write_ext(ext_dir, "ext",
                       "def register(b, n):\n  b.on('e', lambda p, c: None)\n")
            log = NoOpLog()
            bus = EventBus(log)
            load_one(bus, "ext", ext_dir, log)
            self.assertEqual(bus.loaded_extensions(), ["ext"])
            unload_one(bus, "ext")
            self.assertEqual(bus.loaded_extensions(), [])

    def test_reload_is_idempotent_no_duplicate_handlers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ext_dir = Path(tmp) / "extensions"
            ext_dir.mkdir()
            _write_ext(ext_dir, "ext", textwrap.dedent("""
                def register(bus, name):
                    @bus.on('turn_end')
                    def h(payload, ctx): return None
            """))
            log = NoOpLog()
            bus = EventBus(log)
            load_one(bus, "ext", ext_dir, log)
            self.assertEqual(len(bus.handlers("turn_end")), 1)
            load_one(bus, "ext", ext_dir, log)  # reload: clears prior first
            self.assertEqual(len(bus.handlers("turn_end")), 1)

    def test_missing_dir_is_noop(self) -> None:
        log = NoOpLog()
        bus = EventBus(log)
        loaded, failed = load_all(bus, Path("/nonexistent/extensions"), log)
        self.assertEqual(loaded, [])
        self.assertEqual(failed, [])


# --- skill injection (collect_skill_text) ---


class TestSkillInjection(unittest.TestCase):
    def _agent(self, tmp: str) -> Agent:
        config = AppConfig(user_dir=tmp, tools_enabled=True)
        return Agent(config=config, tool_registry=create_default_tool_registry(config))

    def test_no_skills_returns_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(collect_skill_text(self._agent(tmp)), "")

    def test_injects_active_skill_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = self._agent(tmp)
            skills_dir = Path(tmp) / "extensions" / "compaction" / "skills"
            skills_dir.mkdir(parents=True)
            (skills_dir / "compaction.md").write_text("# Compact me\nDo the thing.")
            agent._this_skills = {"compaction/compaction"}
            text = collect_skill_text(agent)
            self.assertIn("Extension skill: compaction", text)
            self.assertIn("Do the thing.", text)

    def test_injects_active_skill_text_legacy_fallback(self) -> None:
        # The old ~/.pyagent/skills/extensions/<key>.md location still resolves
        # as a fallback for the declaring extension.
        with tempfile.TemporaryDirectory() as tmp:
            agent = self._agent(tmp)
            skills_dir = Path(tmp) / "skills" / "extensions"
            skills_dir.mkdir(parents=True)
            (skills_dir / "compaction.md").write_text("# Compact me\nDo the thing.")
            agent._this_skills = {"compaction/compaction"}
            text = collect_skill_text(agent)
            self.assertIn("Extension skill: compaction", text)
            self.assertIn("Do the thing.", text)

    def test_missing_skill_file_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = self._agent(tmp)
            agent._this_skills = {"nonexistent/nonexistent"}
            self.assertEqual(collect_skill_text(agent), "")

    def test_budget_truncation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent = self._agent(tmp)
            skills_dir = Path(tmp) / "extensions" / "big" / "skills"
            skills_dir.mkdir(parents=True)
            big = "X" * (MAX_EXTENSION_SKILLS_CHARS + 500)
            (skills_dir / "big.md").write_text(big)
            agent._this_skills = {"big/big"}
            text = collect_skill_text(agent)
            self.assertLessEqual(len(text), MAX_EXTENSION_SKILLS_CHARS + 200)
            self.assertIn("[truncated", text)

    def test_skills_hidden_from_normal_discovery(self) -> None:
        # ~/.pyagent/skills/extensions/<key>.md must NOT appear in normal skill discovery.
        from pyagent.project_context import list_available_skills
        with tempfile.TemporaryDirectory() as tmp:
            skills_dir = Path(tmp) / "skills" / "extensions"
            skills_dir.mkdir(parents=True)
            (skills_dir / "secret.md").write_text("# secret ext skill")
            agent = self._agent(tmp)
            skill_labels = {
                skill.label for skill in list_available_skills(tmp, user_dir=agent.config.user_dir)
            }
            self.assertNotIn("secret.md", skill_labels)


# --- agent loop wiring ---


class RecordingClient:
    def __init__(self, responses):
        self.responses = responses
        self.calls = 0
        self.seen_messages: list[list[dict]] = []
        self.profile = type("P", (), {"model": "dummy-model"})()

    def chat_stream(self, messages, tools=None):
        self.seen_messages.append(list(messages))
        response = self.responses[self.calls]
        self.calls += 1
        for chunk in response:
            yield chunk

    def list_models(self):
        return {"models": []}


def _make_agent(responses, **cfg_overrides):
    config = AppConfig(max_iterations=2, **cfg_overrides)
    agent = Agent(
        config=config, tool_registry=create_default_tool_registry(config))
    agent.client = RecordingClient(responses)
    return agent


class TestAgentLoopWiring(unittest.TestCase):
    def test_emits_fire_without_handlers_unchanged(self):
        agent = _make_agent([[{"content": "hi"}]])
        events = list(agent.run("hello"))
        self.assertEqual(
            events[-1], {"type": "assistant_done", "content": "hi"})

    def test_input_transform(self):
        agent = _make_agent([[{"content": "ok"}]])

        @agent.bus.on("input", extension="t")
        def transform(payload, ctx):
            return {"action": "transform", "text": "rewritten"}

        list(agent.run("original"))
        self.assertEqual(
            agent.client.seen_messages[0][1]["content"], "rewritten")

    def test_input_handled_skips_llm(self):
        agent = _make_agent([[{"content": "nope"}]])

        @agent.bus.on("input", extension="t")
        def handled(payload, ctx):
            return {"action": "handled"}

        events = list(agent.run("skip me"))
        self.assertEqual(agent.client.calls, 0)
        self.assertEqual(events[-1], {"type": "assistant_done", "content": ""})

    def test_before_agent_start_augments_prompt(self):
        agent = _make_agent([[{"content": "ok"}]])

        @agent.bus.on("before_agent_start", extension="t")
        def inject(payload, ctx):
            return {"system_prompt": payload["system_prompt"] + "\n\nEXTRA"}

        list(agent.run("hi"))
        self.assertIn("EXTRA", agent.messages[0]["content"])

    def test_context_event_prunes_request_only(self):
        agent = _make_agent([[{"content": "ok"}]])

        @agent.bus.on("context", extension="t")
        def prune(payload, ctx):
            return {"messages": payload["messages"][-2:]}

        list(agent.run("hi"))
        sent = agent.client.seen_messages[0]
        self.assertEqual(len(sent), 2)
        self.assertGreater(len(agent.messages), 2)

    def test_tool_call_blocked(self):
        agent = _make_agent([
            [{"tool_calls": [{"id": "c1", "function": {
                "name": "list_files", "arguments": {"path": "."}}}]}],
            [{"content": "done"}],
        ])

        @agent.bus.on("tool_call", extension="t")
        def gate(payload, ctx):
            return {"blocked": True, "reason": "nope"}

        list(agent.run("list"))
        tool_msgs = [m for m in agent.messages if m.get("role") == "tool"]
        self.assertEqual(len(tool_msgs), 1)
        self.assertIn("nope", tool_msgs[0]["content"])

    def test_tool_result_redact(self):
        agent = _make_agent([
            [{"tool_calls": [{"id": "c1", "function": {
                "name": "list_files", "arguments": {"path": "."}}}]}],
            [{"content": "done"}],
        ])

        @agent.bus.on("tool_result", extension="t")
        def redact(payload, ctx):
            return {"content": payload["content"] + "\n[redacted]"}

        list(agent.run("list"))
        tool_msgs = [m for m in agent.messages if m.get("role") == "tool"]
        self.assertIn("[redacted]", tool_msgs[0]["content"])

    def test_tool_result_end_run_skips_the_next_model_call(self):
        agent = _make_agent([
            [{"content": "Checking. "},
             {"tool_calls": [{"id": "c1", "function": {
                 "name": "list_files", "arguments": {"path": "."}}}]}],
            [{"content": "must not be requested"}],
        ])
        turn_ends: list[dict] = []
        agent_ends: list[bool] = []

        @agent.bus.on("tool_result", extension="t")
        def end(payload, ctx):
            return {"end_run": True}

        @agent.bus.on("turn_end", extension="t")
        def on_turn_end(payload, ctx):
            turn_ends.append(payload)

        @agent.bus.on("agent_end", extension="t")
        def on_agent_end(payload, ctx):
            agent_ends.append(True)

        events = list(agent.run("list"))

        self.assertEqual(agent.client.calls, 1)
        self.assertEqual(
            events[-1], {"type": "assistant_done", "content": "Checking. "})
        tool_msgs = [m for m in agent.messages if m.get("role") == "tool"]
        self.assertEqual([m["tool_call_id"] for m in tool_msgs], ["c1"])
        self.assertFalse(tool_msgs[0]["content"].startswith("Not run"))
        self.assertEqual(agent.messages[-1]["role"], "tool")
        self.assertEqual(len(turn_ends), 1)
        self.assertEqual(
            [r["name"] for r in turn_ends[0]["tool_results"]], ["list_files"])
        self.assertEqual(agent_ends, [True])

    def test_tool_result_end_run_answers_later_tool_calls_without_running_them(self):
        agent = _make_agent([
            [{"tool_calls": [
                {"id": "c1", "function": {
                    "name": "list_files", "arguments": {"path": "."}}},
                {"id": "c2", "function": {
                    "name": "list_files", "arguments": {"path": "."}}},
                {"id": "c3", "function": {"name": "", "arguments": {}}},
            ]}],
            [{"content": "must not be requested"}],
        ])
        started: list[str] = []

        @agent.bus.on("tool_call", extension="t")
        def on_call(payload, ctx):
            started.append(payload["tool_call_id"])

        @agent.bus.on("tool_result", extension="t")
        def end_on_first(payload, ctx):
            return {"end_run": payload["tool_call_id"] == "c1"}

        events = list(agent.run("list twice"))

        self.assertEqual(agent.client.calls, 1)
        self.assertEqual(started, ["c1"])
        skipped = "Not run: the run ended after an earlier tool call."
        tool_msgs = [m for m in agent.messages if m.get("role") == "tool"]
        self.assertEqual(
            [m["tool_call_id"] for m in tool_msgs], ["c1", "c2", "c3"])
        self.assertEqual(
            [m["content"] for m in tool_msgs[1:]], [skipped, skipped])
        self.assertEqual(
            [m["name"] for m in tool_msgs], ["list_files", "list_files", "<invalid>"])
        results = {
            event["tool_call_id"]: event for event in events
            if event.get("type") == "tool_result"
        }
        self.assertFalse(results["c1"]["is_error"])
        self.assertEqual(results["c2"]["result"], skipped)
        self.assertTrue(results["c2"]["is_error"])
        self.assertTrue(results["c3"]["is_error"])
        self.assertEqual(
            [event["tool_call_id"] for event in events
             if event.get("type") == "tool_call"],
            ["c1", "c2"],
        )
        self.assertEqual(events[-1], {"type": "assistant_done", "content": ""})

    def test_run_after_end_run_sends_a_complete_conversation(self):
        agent = _make_agent([
            [{"tool_calls": [
                {"id": "c1", "function": {
                    "name": "list_files", "arguments": {"path": "."}}},
                {"id": "c2", "function": {
                    "name": "list_files", "arguments": {"path": "."}}},
            ]}],
            [{"content": "Carrying on."}],
        ])
        ending = [True]

        @agent.bus.on("tool_result", extension="t")
        def end_once(payload, ctx):
            return {"end_run": ending[0]}

        list(agent.run("list"))
        ending[0] = False
        events = list(agent.run("go on"))

        self.assertEqual(agent.client.calls, 2)
        sent = agent.client.seen_messages[1]
        asked = [call["id"] for message in sent
                 for call in message.get("tool_calls", [])]
        answered = [message["tool_call_id"] for message in sent
                    if message.get("role") == "tool"]
        self.assertEqual(asked, ["c1", "c2"])
        self.assertEqual(answered, ["c1", "c2"])
        self.assertEqual(sent[-1], {"role": "user", "content": "go on"})
        self.assertEqual(
            events[-1], {"type": "assistant_done", "content": "Carrying on."})

    def test_tool_result_without_end_run_continues_the_run(self):
        for answer in (None, {}, {"end_run": False}, {"content": "changed"}):
            with self.subTest(answer=answer):
                agent = _make_agent([
                    [{"tool_calls": [{"id": "c1", "function": {
                        "name": "list_files", "arguments": {"path": "."}}}]}],
                    [{"content": "done"}],
                ])

                @agent.bus.on("tool_result", extension="t")
                def passthrough(payload, ctx, answer=answer):
                    return answer

                events = list(agent.run("list"))

                self.assertEqual(agent.client.calls, 2)
                self.assertEqual(
                    events[-1], {"type": "assistant_done", "content": "done"})

    def test_tool_result_end_run_keeps_thinking_on_the_final_event(self):
        agent = _make_agent([
            [{"thinking": "Ask first."},
             {"tool_calls": [{"id": "c1", "function": {
                 "name": "list_files", "arguments": {"path": "."}}}]}],
        ])

        @agent.bus.on("tool_result", extension="t")
        def end(payload, ctx):
            return {"end_run": True}

        events = list(agent.run("list"))

        self.assertEqual(
            events[-1],
            {"type": "assistant_done", "content": "", "thinking": "Ask first."},
        )

    def test_tool_events_include_call_id_and_error_state(self):
        agent = _make_agent([
            [{"tool_calls": [{"id": "c1", "function": {
                "name": "list_files", "arguments": {"path": "."}}}]}],
            [{"content": "done"}],
        ])

        events = list(agent.run("list"))
        tool_call = next(
            event for event in events if event.get("type") == "tool_call"
        )
        tool_result = next(
            event for event in events if event.get("type") == "tool_result"
        )
        self.assertEqual(tool_call["tool_call_id"], "c1")
        self.assertEqual(tool_result["tool_call_id"], "c1")
        self.assertFalse(tool_result["is_error"])

    def test_turn_end_carries_message_count(self):
        agent = _make_agent([[{"content": "ok"}]])
        seen: list[int] = []

        @agent.bus.on("turn_end", extension="t")
        def on_end(payload, ctx):
            seen.append(payload["message_count"])

        list(agent.run("hi"))
        self.assertTrue(seen)
        self.assertTrue(all(isinstance(c, int) for c in seen))

    def test_agent_end_fires(self):
        agent = _make_agent([[{"content": "ok"}]])
        seen: list[bool] = []

        @agent.bus.on("agent_end", extension="t")
        def done(payload, ctx):
            seen.append(True)

        list(agent.run("hi"))
        self.assertEqual(seen, [True])

    def test_model_select_emits_on_set_model(self):
        agent = _make_agent([[{"content": "ok"}]])
        seen: list[str] = []

        @agent.bus.on("model_select", extension="t")
        def on_model(payload, ctx):
            seen.append(payload["model"])

        agent.set_model("gpt-foo")
        self.assertEqual(seen, ["gpt-foo"])

    def test_handler_crash_does_not_halt_loop(self):
        agent = _make_agent([[{"content": "ok"}]])

        @agent.bus.on("turn_start", extension="t")
        def boom(payload, ctx):
            raise RuntimeError("kaboom")

        events = list(agent.run("hi"))
        self.assertEqual(
            events[-1], {"type": "assistant_done", "content": "ok"})


# --- ephemeral skill injection in the loop ---


class TestEphemeralSkills(unittest.TestCase):
    def test_skill_declared_this_turn_appears_next_turn_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            skills_dir = Path(tmp) / "extensions" / "ext" / "skills"
            skills_dir.mkdir(parents=True)
            (skills_dir / "guide.md").write_text("GUIDANCE TEXT")

            agent = _make_agent(
                [[{"content": "a"}], [{"content": "b"}]], user_dir=tmp
            )

            @agent.bus.on("turn_end", extension="ext")
            def declare(payload, ctx):
                ctx.add_skill("guide")

            # Turn 1: skill declared in turn_end; not yet in the prompt.
            list(agent.run("first"))
            self.assertNotIn("GUIDANCE TEXT", agent.messages[0]["content"])
            # Turn 2: skill injected this turn.
            list(agent.run("second"))
            self.assertIn("GUIDANCE TEXT", agent.messages[0]["content"])
            # Turn 3: still declared each turn_end, so persists.
            agent.client = RecordingClient([[{"content": "c"}]])
            list(agent.run("third"))
            self.assertIn("GUIDANCE TEXT", agent.messages[0]["content"])

    def test_skill_auto_expunges_when_no_longer_declared(self):
        with tempfile.TemporaryDirectory() as tmp:
            skills_dir = Path(tmp) / "extensions" / "ext" / "skills"
            skills_dir.mkdir(parents=True)
            (skills_dir / "guide.md").write_text("GUIDANCE TEXT")

            agent = _make_agent(
                [[{"content": "a"}], [{"content": "b"}]], user_dir=tmp
            )
            declare_once = {"done": False}

            @agent.bus.on("turn_end", extension="ext")
            def declare(payload, ctx):
                if not declare_once["done"]:
                    ctx.add_skill("guide")
                    declare_once["done"] = True

            list(agent.run("first"))   # declare
            list(agent.run("second"))  # injected
            self.assertIn("GUIDANCE TEXT", agent.messages[0]["content"])
            agent.client = RecordingClient([[{"content": "c"}]])
            list(agent.run("third"))   # no longer declared -> gone
            self.assertNotIn("GUIDANCE TEXT", agent.messages[0]["content"])

    def test_skill_declared_at_turn_start_appears_this_turn(self):
        # Regression for the one-turn-late race: a skill declared at
        # turn_start (the ollama_coder pattern) must reach the LLM in the SAME
        # turn, not the next one.
        with tempfile.TemporaryDirectory() as tmp:
            skills_dir = Path(tmp) / "extensions" / "ext" / "skills"
            skills_dir.mkdir(parents=True)
            (skills_dir / "guide.md").write_text("GUIDANCE TEXT")

            agent = _make_agent([[{"content": "a"}]], user_dir=tmp)

            @agent.bus.on("turn_start", extension="ext")
            def declare(payload, ctx):
                ctx.add_skill("guide")

            list(agent.run("first"))
            self.assertIn("GUIDANCE TEXT", agent.messages[0]["content"])

    def test_skill_declared_at_turn_start_reaches_llm_request(self):
        # The injected skill must be in the messages actually sent to the LLM,
        # not just in stored history.
        with tempfile.TemporaryDirectory() as tmp:
            skills_dir = Path(tmp) / "extensions" / "ext" / "skills"
            skills_dir.mkdir(parents=True)
            (skills_dir / "guide.md").write_text("GUIDANCE TEXT")

            agent = _make_agent([[{"content": "a"}]], user_dir=tmp)

            @agent.bus.on("turn_start", extension="ext")
            def declare(payload, ctx):
                ctx.add_skill("guide")

            list(agent.run("first"))
            sent = agent.client.seen_messages[0]
            self.assertEqual(sent[0]["role"], "system")
            self.assertIn("GUIDANCE TEXT", sent[0]["content"])

    def test_before_agent_start_augmentation_survives_turn_start_skill(self):
        # A before_agent_start prompt change must not be clobbered when a
        # turn_start handler also injects a skill in the same turn.
        with tempfile.TemporaryDirectory() as tmp:
            skills_dir = Path(tmp) / "extensions" / "ext" / "skills"
            skills_dir.mkdir(parents=True)
            (skills_dir / "guide.md").write_text("GUIDANCE TEXT")

            agent = _make_agent([[{"content": "a"}]], user_dir=tmp)

            @agent.bus.on("before_agent_start", extension="bas")
            def augment(payload, ctx):
                return {"system_prompt": payload["system_prompt"] + "\n\nEXTRA"}

            @agent.bus.on("turn_start", extension="ext")
            def declare(payload, ctx):
                ctx.add_skill("guide")

            list(agent.run("first"))
            content = agent.messages[0]["content"]
            self.assertIn("EXTRA", content)
            self.assertIn("GUIDANCE TEXT", content)


# --- manager (/extension commands) ---


class TestManager(unittest.TestCase):
    def _agent(self, tmp: str) -> Agent:
        config = AppConfig(user_dir=tmp, tools_enabled=True)
        agent = Agent(
            config=config, tool_registry=create_default_tool_registry(config))
        return agent

    def test_list_empty(self):
        from pyagent.extensions.manager import handle_extension_command
        with tempfile.TemporaryDirectory() as tmp:
            agent = self._agent(tmp)
            out = handle_extension_command(agent, [])
            self.assertIn("No extensions", out)

    def test_load_unload_reload_new(self):
        from pyagent.extensions.manager import handle_extension_command
        with tempfile.TemporaryDirectory() as tmp:
            agent = self._agent(tmp)
            # new
            out = handle_extension_command(agent, ["new", "demo"])
            self.assertIn("Created", out)
            self.assertTrue((Path(tmp) / "extensions" /
                            "demo" / "__init__.py").exists())
            self.assertTrue((Path(tmp) / "extensions" /
                            "demo" / "tools" / "demo.py").exists())
            # load
            out = handle_extension_command(agent, ["load", "demo"])
            self.assertIn("Loaded", out)
            self.assertIn("demo", agent.bus.loaded_extensions())
            # list
            out = handle_extension_command(agent, ["list"])
            self.assertIn("demo", out)
            self.assertIn("loaded", out)
            # unload
            out = handle_extension_command(agent, ["unload", "demo"])
            self.assertIn("Unloaded", out)
            self.assertNotIn("demo", agent.bus.loaded_extensions())

            handle_extension_command(agent, ["reload"])
            self.assertNotIn("demo", agent.bus.loaded_extensions())
            out = handle_extension_command(agent, ["load", "demo"])
            self.assertIn("Loaded", out)
            self.assertIn("demo", agent.bus.loaded_extensions())

    def test_unload_not_loaded(self):
        from pyagent.extensions.manager import handle_extension_command
        with tempfile.TemporaryDirectory() as tmp:
            agent = self._agent(tmp)
            out = handle_extension_command(agent, ["unload", "ghost"])
            self.assertIn("not loaded", out)

    def test_new_rejects_bad_name(self):
        from pyagent.extensions.manager import handle_extension_command
        with tempfile.TemporaryDirectory() as tmp:
            agent = self._agent(tmp)
            out = handle_extension_command(agent, ["new", "1bad"])
            self.assertIn("Tool name", out)


if __name__ == "__main__":
    unittest.main()


class UsageStreamTests(unittest.TestCase):
    def _openai_profile(self):
        return ModelProfile(
            name="remote",
            provider="openai_compatible",
            model="gpt-4.1-mini",
            base_url="https://example.com/v1",
            api_key="secret",
        )

    def test_chat_completions_stream_requests_and_emits_usage(self) -> None:
        profile = self._openai_profile()
        usage_chunk = SimpleNamespace(
            choices=[],
            usage=SimpleNamespace(
                prompt_tokens=10, completion_tokens=2, total_tokens=12),
        )
        fake_sdk_client = FakeOpenAIClient(
            stream=[make_chunk(content="Hello"), usage_chunk],
        )
        client = OpenAICompatibleClient(profile=profile)
        client._client_factory = lambda **kwargs: fake_sdk_client

        chunks = list(client.chat_stream(messages=[], tools=None))

        self.assertEqual(chunks[0], {"content": "Hello"})
        self.assertEqual(
            chunks[-1],
            {"usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}},
        )
        self.assertEqual(
            fake_sdk_client.chat.completions.last_create["stream_options"],
            {"include_usage": True},
        )

    def test_chat_completions_retries_without_stream_options_when_rejected(self) -> None:
        import httpx

        profile = self._openai_profile()
        calls: list[dict] = []

        class FlakyCompletions:
            def create(self, **payload):
                calls.append(payload)
                if "stream_options" in payload:
                    raise openai.APIError(
                        "unsupported parameter stream_options",
                        request=httpx.Request(
                            "POST", "https://example.com/v1/chat/completions"),
                        body=None,
                    )
                return iter([make_chunk(content="Hello")])

        fake_sdk_client = SimpleNamespace(
            chat=SimpleNamespace(completions=FlakyCompletions()))
        client = OpenAICompatibleClient(profile=profile)
        client._client_factory = lambda **kwargs: fake_sdk_client

        chunks = list(client.chat_stream(messages=[], tools=None))

        self.assertEqual(chunks, [{"content": "Hello"}])
        self.assertEqual(len(calls), 2)
        self.assertNotIn("stream_options", calls[1])

    def test_responses_stream_emits_usage_from_completed_event(self) -> None:
        profile = ModelProfile(
            name="responses",
            provider="openai",
            model="gpt-4.1-mini",
            base_url="https://api.openai.com/v1",
            api_mode="responses",
            api_key="secret",
        )
        fake_sdk_client = FakeOpenAIClient(
            response_streams=[
                [
                    make_response_event(
                        "response.completed",
                        response=SimpleNamespace(
                            output=[],
                            usage=SimpleNamespace(
                                input_tokens=123,
                                output_tokens=7,
                                total_tokens=130,
                            ),
                        ),
                    ),
                ]
            ]
        )
        client = OpenAIResponsesClient(profile)
        client._client_factory = lambda **kwargs: fake_sdk_client

        chunks = list(client.chat_stream(
            messages=[{"role": "user", "content": "hi"}]))

        self.assertIn(
            {"usage": {"prompt_tokens": 123, "completion_tokens": 7, "total_tokens": 130}},
            chunks,
        )

    def test_ollama_stream_emits_usage_from_final_chunk(self) -> None:
        profile = ModelProfile(
            name="local",
            provider="ollama",
            model="llama3.1",
            base_url="http://localhost:11434",
        )
        lines = [
            '{"message": {"role": "assistant", "content": "Hi"}, "done": false}',
            '{"message": {"role": "assistant", "content": "!"}, "done": false}',
            '{"message": {"role": "assistant", "content": ""}, "done": true, '
            '"prompt_eval_count": 42, "eval_count": 5}',
        ]

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def raise_for_status(self):
                return None

            def iter_lines(self, decode_unicode=True):
                return iter(lines)

        class FakeSession:
            def __init__(self):
                self.posts = []

            def post(self, url, json=None, stream=None, timeout=None, headers=None):
                self.posts.append(json)
                return FakeResponse()

            def close(self):
                return None

        client = OllamaClient(profile)
        client.session = FakeSession()

        chunks = list(client.chat_stream([{"role": "user", "content": "hi"}]))

        self.assertEqual(chunks[0], {"content": "Hi"})
        self.assertEqual(chunks[-1], {
            "usage": {"prompt_tokens": 42, "completion_tokens": 5, "total_tokens": 47}
        })


class OllamaThinkingTests(unittest.TestCase):
    def test_ollama_stream_emits_thinking_and_sends_think_flag(self) -> None:
        profile = ModelProfile(
            name="local",
            provider="ollama",
            model="thinking-model",
            base_url="http://localhost:11434",
            thinking="auto",
        )
        lines = [
            '{"message": {"role": "assistant", "thinking": "Think "}, "done": false}',
            '{"message": {"role": "assistant", "thinking": "carefully."}, "done": false}',
            '{"message": {"role": "assistant", "content": "Answer"}, "done": false}',
            '{"message": {"role": "assistant", "content": ""}, "done": true}',
        ]

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def raise_for_status(self):
                return None

            def iter_lines(self, decode_unicode=True):
                return iter(lines)

        class FakeSession:
            def __init__(self):
                self.posts = []

            def post(self, url, json=None, stream=None, timeout=None, headers=None):
                self.posts.append(json)
                return FakeResponse()

            def close(self):
                return None

        client = OllamaClient(profile)
        client.session = FakeSession()

        chunks = list(client.chat_stream([{"role": "user", "content": "hi"}]))

        self.assertEqual(
            chunks,
            [
                {"thinking": "Think "},
                {"thinking": "carefully."},
                {"content": "Answer"},
            ],
        )
        self.assertIs(client.session.posts[0]["think"], True)
