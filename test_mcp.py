"""Tests for MCP (Model Context Protocol) support."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

from pyagent import mcp_config
from pyagent import mcp_runtime
from pyagent.mcp_config import (
    McpConfigError,
    McpServerConfig,
    load_mcp_config,
    preserve_redacted_values,
    qualify_tool_name,
    redacted_server_dict,
    resolve_server,
    save_mcp_config,
    server_from_dict,
    set_server_enabled,
    upsert_server,
    remove_server,
    validate_server_name,
)
from pyagent.mcp_runtime import (
    get_mcp_manager,
    render_tool_result,
    shutdown_mcp_manager,
)
from pyagent.tools import MCP_ORIGIN, create_default_tool_registry
from pyagent.tools import ToolSpec

try:
    import mcp  # noqa: F401
    MCP_AVAILABLE = True
except ImportError:  # pragma: no cover
    MCP_AVAILABLE = False

FAKE_SERVER = '''
from mcp.server.mcpserver import MCPServer

server = MCPServer(name="fake", version="0.1.0")

@server.tool()
def echo(text: str) -> str:
    """Echo the input text back."""
    return f"echo: {text}"

@server.tool()
def add(a: int, b: int) -> str:
    """Add two integers."""
    return str(a + b)

@server.tool()
def fail() -> str:
    """Always fails."""
    raise RuntimeError("boom")

if __name__ == "__main__":
    server.run("stdio")
'''


def write_fake_server(directory: Path) -> Path:
    path = directory / "fake_mcp_server.py"
    path.write_text(FAKE_SERVER)
    return path


def write_config(user_dir: Path, servers: dict) -> Path:
    user_dir.mkdir(parents=True, exist_ok=True)
    path = user_dir / "mcp.json"
    path.write_text(json.dumps({"version": 1, "mcpServers": servers}))
    return path


class McpConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.user_dir = Path(self.tmp.name)

    def test_missing_file_yields_empty_config(self):
        config = load_mcp_config(user_dir=str(self.user_dir))
        self.assertEqual(config.servers, ())

    def test_round_trip_stdio_and_http(self):
        path = self.user_dir / "mcp.json"
        servers = {
            "fake": McpServerConfig(
                name="fake", transport="stdio", command="python3",
                args=("server.py",), env={"TOKEN": "abc"}, cwd="/tmp",
            ),
            "web": McpServerConfig(
                name="web", transport="http", url="https://example.com/mcp",
                headers={"Authorization": "Bearer xyz"},
            ),
        }
        save_mcp_config(servers, path)
        self.assertEqual((path.stat().st_mode & 0o777), 0o600)
        loaded = load_mcp_config(path)
        self.assertEqual([s.name for s in loaded.servers], ["fake", "web"])
        fake = loaded.get("fake")
        self.assertEqual(fake.args, ("server.py",))
        self.assertEqual(fake.env, {"TOKEN": "abc"})
        self.assertEqual(loaded.get("web").headers, {
                         "Authorization": "Bearer xyz"})

    def test_preserve_redacted_values_restores_only_masked_secrets(self):
        stdio = McpServerConfig(
            name="fake", transport="stdio", command="python3",
            env={"TOKEN": "secret", "EMPTY": ""},
        )
        redacted = redacted_server_dict(stdio)
        merged = preserve_redacted_values(stdio, {
            "env": {**redacted["env"], "NEW": "value"},
        })
        self.assertEqual(
            merged["env"],
            {"TOKEN": "secret", "EMPTY": "", "NEW": "value"},
        )
        replaced = preserve_redacted_values(
            stdio, {"env": {"TOKEN": "replacement"}})
        self.assertEqual(replaced["env"], {"TOKEN": "replacement"})

        web = McpServerConfig(
            name="web", transport="http",
            url="https://user:pass@example.com/mcp?token=secret",
            headers={"Authorization": "Bearer secret"},
        )
        redacted_web = redacted_server_dict(web)
        merged_web = preserve_redacted_values(web, {
            "url": redacted_web["url"],
            "headers": redacted_web["headers"],
        })
        self.assertEqual(merged_web["url"], web.url)
        self.assertEqual(
            merged_web["headers"], {"Authorization": "Bearer secret"})

    def test_unknown_server_keys_preserved(self):
        path = self.user_dir / "mcp.json"
        path.write_text(json.dumps({
            "version": 1,
            "mcpServers": {"fake": {"command": "x", "futureField": {"a": 1}}},
        }))
        config = load_mcp_config(path)
        self.assertEqual(config.get("fake").extra, {"futureField": {"a": 1}})
        upsert_server(config.get("fake"), path=path, replace=True)
        raw = json.loads(path.read_text())
        self.assertEqual(raw["mcpServers"]["fake"]["futureField"], {"a": 1})

    def test_invalid_json_raises(self):
        path = self.user_dir / "mcp.json"
        path.write_text("{not json")
        with self.assertRaises(McpConfigError):
            load_mcp_config(path)

    def test_version_too_new_rejected(self):
        path = self.user_dir / "mcp.json"
        path.write_text(json.dumps({"version": 999, "mcpServers": {}}))
        with self.assertRaises(McpConfigError):
            load_mcp_config(path)

    def test_conflicting_transport_rejected(self):
        with self.assertRaises(McpConfigError):
            server_from_dict(
                "x", {"command": "run", "url": "https://a.example.com/mcp"})

    def test_missing_transport_rejected(self):
        with self.assertRaises(McpConfigError):
            server_from_dict("x", {})

    def test_http_requires_http_scheme(self):
        with self.assertRaises(McpConfigError):
            server_from_dict("x", {"url": "ftp://example.com/mcp"})

    def test_invalid_server_name_rejected(self):
        for bad in ("", "Has Space", "ümlaut", "a" * 33, "dot.name"):
            with self.assertRaises(McpConfigError, msg=bad):
                validate_server_name(bad)
        self.assertEqual(validate_server_name("ok-name_1"), "ok-name_1")

    def test_env_expansion_and_missing(self):
        server = McpServerConfig(
            name="s", transport="stdio", command="run",
            args=("--token", "${MCP_TEST_TOKEN}"),
            env={"KEY": "${MCP_TEST_KEY}"},
        )
        resolved = resolve_server(server, environ={"MCP_TEST_TOKEN": "abc"})
        self.assertEqual(resolved.args, ("--token", "abc"))
        self.assertEqual(resolved.missing_env, ("MCP_TEST_KEY",))
        self.assertEqual(resolved.env["KEY"], "")

    def test_require_per_run_auth_round_trip_and_validation(self):
        server = server_from_dict(
            "web",
            {
                "url": "https://example.com/mcp",
                "require_per_run_auth": True,
            },
        )
        self.assertTrue(server.require_per_run_auth)
        payload = mcp_config.server_to_dict(server)
        self.assertTrue(payload["require_per_run_auth"])
        self.assertTrue(
            server_from_dict("web", payload).require_per_run_auth)

        with self.assertRaises(McpConfigError):
            server_from_dict(
                "web",
                {"url": "https://example.com/mcp", "require_per_run_auth": "yes"},
            )
        with self.assertRaises(McpConfigError):
            server_from_dict(
                "local",
                {"command": "python", "require_per_run_auth": True},
            )
        with self.assertRaises(McpConfigError):
            server_from_dict(
                "web",
                {
                    "url": "https://example.com/mcp?token=static",
                    "require_per_run_auth": True,
                },
            )

    def test_require_per_run_auth_rejects_url_credentials_and_fragments(self):
        urls = (
            "https://user:pass@example.com/mcp",
            "https://example.com/mcp#access_token=secret",
            "https://user:pass@example.com/mcp?token=static#fragment",
        )
        for url in urls:
            with self.subTest(url=url), self.assertRaisesRegex(
                McpConfigError, "credentials, query parameters, or fragments"
            ):
                server_from_dict(
                    "web",
                    {
                        "url": url,
                        "require_per_run_auth": True,
                    },
                )

    def test_per_run_headers_override_static_before_expansion(self):
        server = server_from_dict(
            "web",
            {
                "url": "https://example.com/mcp",
                "headers": {
                    "Authorization": "Bearer ${STATIC_TOKEN}",
                    "X-Static": "${STATIC_OTHER}",
                },
            },
        )
        first = resolve_server(
            server,
            environ={"STATIC_OTHER": "other"},
            header_overrides={"authorization": "Bearer user-one"},
        )
        second = resolve_server(
            server,
            environ={"STATIC_OTHER": "other"},
            header_overrides={"authorization": "Bearer user-two"},
        )
        self.assertTrue(first.ephemeral)
        self.assertEqual(first.headers["authorization"], "Bearer user-one")
        self.assertEqual(first.headers["X-Static"], "other")
        self.assertEqual(first.missing_env, ())
        self.assertNotIn("STATIC_TOKEN", first.missing_env)
        # Credential values must not influence the persistent fingerprint.
        self.assertEqual(first.fingerprint, second.fingerprint)
        self.assertNotIn("user-one", first.fingerprint)

    def test_fingerprint_changes_with_config(self):
        base = McpServerConfig(name="s", transport="stdio", command="a")
        other = McpServerConfig(name="s", transport="stdio", command="b")
        self.assertNotEqual(
            resolve_server(base, environ={}).fingerprint,
            resolve_server(other, environ={}).fingerprint,
        )

    def test_redaction_masks_secrets(self):
        server = McpServerConfig(
            name="s", transport="http",
            url="https://user:pass@example.com/mcp?token=sekret",
            headers={"Authorization": "Bearer abc"},
        )
        redacted = redacted_server_dict(server)
        self.assertNotIn("pass", redacted["url"])
        self.assertNotIn("sekret", redacted["url"])
        self.assertEqual(redacted["headers"]["Authorization"], "********")

    def test_upsert_remove_enable(self):
        path = self.user_dir / "mcp.json"
        server = McpServerConfig(name="s1", transport="stdio", command="true")
        upsert_server(server, path=path)
        self.assertEqual(len(load_mcp_config(path).servers), 1)
        with self.assertRaises(McpConfigError):
            upsert_server(server, path=path)  # no replace
        updated = set_server_enabled("s1", False, path=path)
        self.assertFalse(updated.enabled)
        self.assertTrue(remove_server("s1", path=path))
        self.assertFalse(remove_server("s1", path=path))

    def test_upsert_preserves_unknown_keys_of_entry(self):
        path = self.user_dir / "mcp.json"
        path.write_text(json.dumps({
            "version": 1,
            "mcpServers": {"s1": {"command": "old", "futureField": 42}},
        }))
        server = McpServerConfig(name="s1", transport="stdio", command="new")
        upsert_server(server, path=path, replace=True)
        raw = json.loads(path.read_text())["mcpServers"]["s1"]
        self.assertEqual(raw["command"], "new")
        self.assertEqual(raw["futureField"], 42)


class QualifyToolNameTests(unittest.TestCase):
    def test_simple(self):
        self.assertEqual(qualify_tool_name("fake", "echo"), "mcp__fake__echo")

    def test_special_characters_sanitized(self):
        name = qualify_tool_name("my server", "tool/name.with.dots")
        self.assertRegex(
            name, r"^mcp__my_server__tool_name_with_dots-[0-9a-f]{8}$")

    def test_long_names_truncated_to_64(self):
        name = qualify_tool_name("s" * 24, "t" * 100)
        self.assertLessEqual(len(name), 64)
        self.assertTrue(name.startswith("mcp__"))

    def test_uniqueness_after_sanitization(self):
        a = qualify_tool_name("a b", "x")
        b = qualify_tool_name("a_b", "x")
        self.assertNotEqual(a, b)


class _McpTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.user_dir = Path(self.tmp.name) / "user"
        self.user_dir.mkdir(parents=True)
        self.addCleanup(shutdown_mcp_manager)

    def write_fake(self, name="fake"):
        server_path = write_fake_server(Path(self.tmp.name))
        return server_path

    def make_config(self, servers: dict) -> None:
        write_config(self.user_dir, servers)

    def fake_server_entry(self):
        script = write_fake_server(Path(self.tmp.name))
        return {"command": sys.executable, "args": [str(script)]}


@unittest.skipUnless(MCP_AVAILABLE, "mcp package not installed")
class McpRuntimeTests(_McpTestCase):
    def test_discovery_and_call(self):
        self.make_config({"fake": self.fake_server_entry()})
        result = get_mcp_manager().ensure_tools(
            user_dir=str(self.user_dir), connect_timeout=10)
        self.assertEqual([s.status for s in result.servers], ["ok"])
        names = [spec.name for spec in result.specs]
        self.assertEqual(
            sorted(names), ["mcp__fake__add", "mcp__fake__echo", "mcp__fake__fail"])
        echo = next(s for s in result.specs if s.name == "mcp__fake__echo")
        self.assertEqual(echo.handler(
            text="hi").strip().splitlines()[0], "echo: hi")

    def test_tool_error_is_reported_not_raised(self):
        self.make_config({"fake": self.fake_server_entry()})
        result = get_mcp_manager().ensure_tools(
            user_dir=str(self.user_dir), connect_timeout=10)
        fail = next(s for s in result.specs if s.name == "mcp__fake__fail")
        self.assertTrue(fail.handler().startswith("Error:"))

    def test_broken_server_does_not_break_discovery(self):
        self.make_config({
            "ghost": {"command": "definitely-not-a-real-binary-xyz"},
        })
        result = get_mcp_manager().ensure_tools(
            user_dir=str(self.user_dir), connect_timeout=5)
        self.assertEqual(result.servers[0].status, "error")
        self.assertEqual(result.specs, [])

    def test_missing_env_var_reported(self):
        entry = self.fake_server_entry()
        entry["env"] = {"TOKEN": "${PYAGENT_TEST_MISSING_VAR_XYZ}"}
        self.make_config({"fake": entry})
        result = get_mcp_manager().ensure_tools(
            user_dir=str(self.user_dir), connect_timeout=5)
        self.assertEqual(result.servers[0].status, "error")
        self.assertIn("PYAGENT_TEST_MISSING_VAR_XYZ", result.servers[0].error)

    def test_disabled_server_not_connected(self):
        entry = self.fake_server_entry()
        entry["enabled"] = False
        self.make_config({"fake": entry})
        result = get_mcp_manager().ensure_tools(
            user_dir=str(self.user_dir), connect_timeout=5)
        self.assertEqual(result.servers[0].status, "disabled")
        self.assertEqual(result.specs, [])

    def test_sessions_are_pooled(self):
        self.make_config({"fake": self.fake_server_entry()})
        manager = get_mcp_manager()
        manager.ensure_tools(user_dir=str(self.user_dir), connect_timeout=10)
        session_count = len(manager._sessions)
        manager.ensure_tools(user_dir=str(self.user_dir), connect_timeout=10)
        self.assertEqual(len(manager._sessions), session_count)

    def test_config_change_reconnects(self):
        self.make_config({"fake": self.fake_server_entry()})
        manager = get_mcp_manager()
        first = manager.ensure_tools(
            user_dir=str(self.user_dir), connect_timeout=10)
        first_fp = next(iter(manager._sessions))
        self.make_config(
            {"fake": {**self.fake_server_entry(), "env": {"EXTRA": "1"}}})
        second = manager.ensure_tools(
            user_dir=str(self.user_dir), connect_timeout=10)
        second_fp = next(iter(manager._sessions))
        self.assertNotEqual(first_fp, second_fp)
        self.assertEqual(second.servers[0].status, "ok")

    def test_reload(self):
        self.make_config({"fake": self.fake_server_entry()})
        manager = get_mcp_manager()
        result = manager.reload(user_dir=str(
            self.user_dir), connect_timeout=10)
        self.assertEqual(result.servers[0].status, "ok")

    def test_test_server_reports_tools(self):
        self.make_config({"fake": self.fake_server_entry()})
        result = get_mcp_manager().test_server(
            "fake", user_dir=str(self.user_dir), timeout=10)
        self.assertTrue(result["ok"])
        self.assertEqual(result["tool_count"], 3)

    def test_registry_collision_prefers_builtin_and_external(self):
        spec = ToolSpec(
            name="list_files",
            description="mcp imposter",
            parameters={"type": "object", "properties": {}},
            handler=lambda **_: "mcp",
        )
        from pyagent.tools import MCP_ORIGIN, BUILTIN_ORIGIN, EXTERNAL_ORIGIN

        registry = create_default_tool_registry(mcp_specs=[spec])
        self.assertEqual(registry.origin("list_files"), BUILTIN_ORIGIN)
        self.assertIn("mcp", [c.loser_origin for c in registry.collisions()])
        registry = create_default_tool_registry(
            external_specs=[ToolSpec(
                name="mcp__fake__echo", description="x",
                parameters={"type": "object", "properties": {}},
                handler=lambda **_: "external",
            )],
            mcp_specs=[ToolSpec(
                name="mcp__fake__echo", description="y",
                parameters={"type": "object", "properties": {}},
                handler=lambda **_: "mcp",
            )],
        )
        self.assertEqual(registry.origin("mcp__fake__echo"), EXTERNAL_ORIGIN)

    def test_restricted_supports_globs(self):
        spec = ToolSpec(
            name="mcp__fake__echo", description="x",
            parameters={"type": "object", "properties": {}},
            handler=lambda **_: "mcp",
        )
        registry = create_default_tool_registry(mcp_specs=[spec])
        names = registry.restricted(["mcp__fake__*"]).names()
        self.assertEqual(names, ["mcp__fake__echo"])

    def test_render_tool_result_variants(self):
        class Block:
            def __init__(self, type_, **kw):
                self.type = type_
                self.__dict__.update(kw)

        class Result:
            def __init__(self, content, is_error=False, structured_content=None):
                self.content = content
                self.is_error = is_error
                self.structured_content = structured_content

        text = render_tool_result(Result([Block("text", text="hello")]))
        self.assertEqual(text, "hello")

        err = render_tool_result(
            Result([Block("text", text="nope")], is_error=True))
        self.assertTrue(err.startswith("Error:"))

        img = render_tool_result(
            Result([Block("image", mime_type="image/png")]))
        self.assertIn("image omitted", img)

        redundant = render_tool_result(
            Result([Block("text", text="echo hi")], structured_content={"result": "echo hi"}))
        self.assertEqual(redundant, "echo hi")

        structured = render_tool_result(
            Result([Block("text", text="done")], structured_content={"count": 3}))
        self.assertIn('"count": 3', structured)


class McpAgentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.user_dir = Path(self.tmp.name) / "user"
        self.user_dir.mkdir(parents=True)
        self.profiles = Path(self.tmp.name) / "profiles.json"
        self.profiles.write_text(json.dumps({
            "default_profile": "test",
            "profiles": {
                "test": {"provider": "ollama", "model": "test-model",
                         "base_url": "http://localhost:11434"},
            },
        }))
        self.addCleanup(shutdown_mcp_manager)

    def _config(self, **overrides):
        from pyagent.config import AppConfig
        params = dict(
            user_dir=str(self.user_dir),
            model_profiles_path=str(self.profiles),
            system_prompt_path=str(Path(self.tmp.name) / "system.txt"),
            mcp_connect_timeout=10.0,
        )
        params.update(overrides)
        return AppConfig(**params)

    @unittest.skipUnless(MCP_AVAILABLE, "mcp package not installed")
    def test_agent_registers_mcp_tools(self):
        server = write_fake_server(Path(self.tmp.name))
        write_config(self.user_dir, {
                     "fake": {"command": sys.executable, "args": [str(server)]}})
        from pyagent.agent import Agent

        agent = Agent(config=self._config(), workspace=self.tmp.name)
        try:
            names = agent.tool_registry.names()
            self.assertIn("mcp__fake__echo", names)
            self.assertEqual(agent.tool_registry.origin(
                "mcp__fake__echo"), MCP_ORIGIN)
            out = agent.tool_registry.execute(
                "mcp__fake__echo", {"text": "hi"})
            self.assertIn("echo: hi", out)
        finally:
            agent.close()

    def test_agent_mcp_disabled_registers_nothing(self):
        server = write_fake_server(Path(self.tmp.name))
        write_config(self.user_dir, {
                     "fake": {"command": sys.executable, "args": [str(server)]}})
        from pyagent.agent import Agent

        agent = Agent(config=self._config(
            mcp_enabled=False), workspace=self.tmp.name)
        try:
            self.assertFalse(any(n.startswith("mcp__")
                             for n in agent.tool_registry.names()))
            self.assertIsNone(agent.mcp_discovery)
        finally:
            agent.close()


class McpApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.user_dir = Path(self.tmp.name) / "user"
        self.user_dir.mkdir(parents=True)
        self.env = mock.patch.dict(
            os.environ, {"PYAGENT_USER_DIR": str(self.user_dir)})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.addCleanup(shutdown_mcp_manager)
        from fastapi.testclient import TestClient
        from pyagent.api import create_app
        self.client = TestClient(create_app())
        self.addCleanup(self.client.close)

    def test_crud_round_trip(self):
        server = write_fake_server(Path(self.tmp.name))
        response = self.client.post("/mcp", json={
            "name": "fake", "command": sys.executable, "args": [str(server)],
            "env": {"SECRET": "supersecret"},
        })
        self.assertEqual(response.status_code, 201, response.text)
        body = response.json()
        self.assertEqual(body["env"], {"SECRET": "********"})

        response = self.client.get("/mcp")
        self.assertEqual(response.status_code, 200)
        servers = response.json()["servers"]
        self.assertEqual(servers[0]["name"], "fake")
        self.assertEqual(servers[0]["env"], {"SECRET": "********"})
        self.assertEqual(servers[0]["status"], "ok")
        self.assertEqual(servers[0]["tool_count"], 3)

        response = self.client.post("/mcp/fake/test")
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["ok"])

        response = self.client.post("/mcp/fake/disable")
        self.assertEqual(response.status_code, 200)
        self.assertFalse(response.json()["enabled"])

        tools = self.client.get("/tools").json()
        self.assertEqual(tools["mcp"], [])

        response = self.client.post("/mcp/fake/enable")
        self.assertTrue(response.json()["enabled"])

        response = self.client.put("/mcp/fake", json={"env": {"OTHER": "x"}})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["env"], {"OTHER": "********"})

        response = self.client.delete("/mcp/fake")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.client.get("/mcp").json()["servers"], [])

    def test_update_preserves_redacted_secrets(self):
        write_config(self.user_dir, {
            "fake": {
                "command": "python", "args": ["server.py"],
                "env": {"TOKEN": "secret"}, "cwd": "/tmp",
            },
            "web": {
                "url": "https://user:pass@example.com/mcp?token=secret",
                "headers": {"Authorization": "Bearer secret"},
            },
        })
        parsed = load_mcp_config(user_dir=self.user_dir)

        fake = parsed.get("fake")
        redacted = redacted_server_dict(fake)
        response = self.client.put("/mcp/fake", json={
            "env": redacted["env"], "cwd": "/srv",
        })
        self.assertEqual(response.status_code, 200, response.text)
        stored = load_mcp_config(user_dir=self.user_dir).get("fake")
        self.assertEqual(stored.env, {"TOKEN": "secret"})
        self.assertEqual(stored.cwd, "/srv")

        response = self.client.put(
            "/mcp/fake", json={"env": {"TOKEN": "replacement"}})
        self.assertEqual(response.status_code, 200, response.text)
        stored = load_mcp_config(user_dir=self.user_dir).get("fake")
        self.assertEqual(stored.env, {"TOKEN": "replacement"})

        web = parsed.get("web")
        redacted_web = redacted_server_dict(web)
        response = self.client.put("/mcp/web", json={
            "url": redacted_web["url"],
            "headers": redacted_web["headers"],
        })
        self.assertEqual(response.status_code, 200, response.text)
        stored = load_mcp_config(user_dir=self.user_dir).get("web")
        self.assertEqual(stored.url, web.url)
        self.assertEqual(
            stored.headers, {"Authorization": "Bearer secret"})

    def test_create_conflict_and_validation(self):
        write_config(self.user_dir, {"dup": {"command": "true"}})
        response = self.client.post(
            "/mcp", json={"name": "dup", "command": "true"})
        self.assertEqual(response.status_code, 409)
        response = self.client.post(
            "/mcp", json={"name": "bad name", "command": "true"})
        self.assertEqual(response.status_code, 400)
        response = self.client.post(
            "/mcp", json={"name": "both", "command": "true", "url": "https://x.example.com/mcp"})
        self.assertEqual(response.status_code, 400)
        response = self.client.get("/mcp/missing")
        self.assertEqual(response.status_code, 404)

    @unittest.skipUnless(MCP_AVAILABLE, "mcp package not installed")
    def test_tools_endpoint_lists_mcp_tools(self):
        server = write_fake_server(Path(self.tmp.name))
        write_config(self.user_dir, {
                     "fake": {"command": sys.executable, "args": [str(server)]}})
        response = self.client.get("/tools")
        self.assertEqual(response.status_code, 200)
        names = [tool["name"] for tool in response.json()["mcp"]]
        self.assertIn("mcp__fake__echo", names)


class McpCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.user_dir = str(Path(self.tmp.name) / "user")
        self.env = mock.patch.dict(
            os.environ, {"PYAGENT_USER_DIR": self.user_dir})
        self.env.start()
        self.addCleanup(self.env.stop)

    def _run(self, argv):
        from pyagent.main import main
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                main(argv)
            except SystemExit as exc:
                return exc.code or 0, buf.getvalue()
        return 0, buf.getvalue()

    def test_add_list_remove_flow(self):
        server = write_fake_server(Path(self.tmp.name))
        code, out = self._run(
            ["mcp", "add", "fake", "--command", sys.executable, "--arg", str(server)])
        self.assertEqual(code, 0, out)
        code, out = self._run(["mcp", "list", "--no-connect"])
        self.assertEqual(code, 0)
        self.assertIn("fake", out)
        code, out = self._run(["mcp", "disable", "fake"])
        self.assertEqual(code, 0)
        code, out = self._run(["mcp", "remove", "fake"])
        self.assertEqual(code, 0)
        config = load_mcp_config(user_dir=self.user_dir)
        self.assertEqual(config.servers, ())

    def test_add_rejects_bad_name(self):
        code, out = self._run(["mcp", "add", "Bad Name", "--command", "true"])
        self.assertEqual(code, 2)

    def test_require_per_run_auth_flag_round_trip(self):
        code, out = self._run([
            "mcp", "add", "unifi", "--url", "https://example.com/mcp",
            "--require-per-run-auth",
        ])
        self.assertEqual(code, 0, out)
        server = load_mcp_config(user_dir=self.user_dir).get("unifi")
        self.assertIsNotNone(server)
        self.assertTrue(server.require_per_run_auth)

        code, out = self._run([
            "mcp", "update", "unifi", "--no-require-per-run-auth",
        ])
        self.assertEqual(code, 0, out)
        server = load_mcp_config(user_dir=self.user_dir).get("unifi")
        self.assertIsNotNone(server)
        self.assertFalse(server.require_per_run_auth)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(MCP_AVAILABLE, "mcp package not installed")
class McpHttpTransportTests(_McpTestCase):
    def test_streamable_http_round_trip(self):
        try:
            import uvicorn
            from mcp.server.mcpserver import MCPServer
        except ImportError:
            self.skipTest("uvicorn or mcp server extras not available")

        import socket
        import threading
        import time

        server = MCPServer(name="httpfake", version="0.1.0")

        @server.tool()
        def greet(name: str) -> str:
            """Greet someone over HTTP."""
            return f"hello {name}"

        app = server.streamable_http_app()
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()

        config = uvicorn.Config(app, host="127.0.0.1",
                                port=port, log_level="error")
        instance = uvicorn.Server(config)
        thread = threading.Thread(target=instance.run, daemon=True)
        thread.start()
        deadline = time.time() + 15
        while not instance.started and time.time() < deadline:
            time.sleep(0.05)
        try:
            self.make_config({"web": {"url": f"http://127.0.0.1:{port}/mcp"}})
            result = get_mcp_manager().ensure_tools(
                user_dir=str(self.user_dir), connect_timeout=10)
            self.assertEqual(result.servers[0].status, "ok")
            greet = next(s for s in result.specs if s.name ==
                         "mcp__web__greet")
            self.assertEqual(greet.handler(
                name="agent").strip().splitlines()[0], "hello agent")
        finally:
            instance.should_exit = True
            thread.join(timeout=5)


class McpPerRunRedactionTests(unittest.TestCase):
    def secrets(self, headers):
        return mcp_runtime._secret_values({"unifi": headers})

    def test_values_below_the_minimum_length_are_not_secrets(self):
        short = "1" * (mcp_runtime.MIN_REDACTED_VALUE_LENGTH - 1)
        self.assertEqual(
            self.secrets({"Workspace-Id": "1", "X-Tenant": short}), ())

    def test_values_at_the_minimum_length_are_secrets(self):
        value = "a" * mcp_runtime.MIN_REDACTED_VALUE_LENGTH
        self.assertEqual(self.secrets({"X-Api-Key": value}), (value,))

    def test_credential_is_also_redacted_without_its_scheme(self):
        self.assertEqual(
            self.secrets({"Authorization": "Bearer ana-token"}),
            ("Bearer ana-token", "ana-token"),
        )

    def test_short_credential_is_redacted_only_with_its_scheme(self):
        self.assertEqual(
            self.secrets({"Authorization": "Bearer abc"}), ("Bearer abc",))

    def test_redaction_leaves_text_matching_short_values_intact(self):
        secrets = self.secrets({
            "Authorization": "Bearer ana-token",
            "Workspace-Id": "1",
        })
        self.assertEqual(
            mcp_runtime._redact_text(
                "id 4c281496, 12 items, token ana-token", secrets),
            "id 4c281496, 12 items, token ********",
        )


@unittest.skipUnless(MCP_AVAILABLE, "mcp package not installed")
class McpPerRunAuthTests(_McpTestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import uvicorn
            from mcp.server.mcpserver import MCPServer, Context
            from mcp.types import ListToolsResult
            globals()["Context"] = Context
        except ImportError as exc:
            raise unittest.SkipTest("uvicorn or mcp server extras not available") from exc

        import socket
        import threading
        import time

        class UserServer(MCPServer):
            async def _handle_list_tools(self, ctx, params):
                tools = await self.list_tools()
                token = ctx.request.headers.get("authorization", "")
                if token.startswith("Bearer bad"):
                    raise RuntimeError("invalid token")
                if token.startswith("Bearer ben"):
                    tools = [tool for tool in tools if tool.name == "read"]
                elif not token.startswith("Bearer "):
                    tools = []
                return ListToolsResult(tools=tools)

        cls.user_server_class = UserServer
        server = UserServer(name="unifi", version="1.0")
        UserServer.seen_tokens = []

        @server.tool()
        def read(ctx: Context) -> str:
            """Read data."""
            UserServer.seen_tokens.append(
                ctx.headers.get("authorization", ""))
            return "read-ok"

        @server.tool()
        def admin() -> str:
            """Administer data."""
            return "admin-ok"

        @server.tool()
        def whoami(ctx: Context) -> str:
            """Echo the caller's authorization header."""
            return str(ctx.headers.get("authorization", ""))

        @server.tool()
        def workflows(ctx: Context) -> str:
            """List workflow ids and counts for the caller's workspace."""
            workspace = ctx.headers.get("workspace-id", "")
            return f"workspace {workspace}: id 4c281496-11aa, 12 items"

        app = server.streamable_http_app()
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        cls.port = sock.getsockname()[1]
        sock.close()
        cls.instance = uvicorn.Server(uvicorn.Config(
            app, host="127.0.0.1", port=cls.port, log_level="error"))
        cls.thread = threading.Thread(target=cls.instance.run, daemon=True)
        cls.thread.start()
        deadline = time.time() + 15
        while not cls.instance.started and time.time() < deadline:
            time.sleep(0.05)
        if not cls.instance.started:
            raise unittest.SkipTest("MCP HTTP server did not start")

    @classmethod
    def tearDownClass(cls):
        cls.instance.should_exit = True
        cls.thread.join(timeout=5)

    def setUp(self):
        super().setUp()
        self.url = f"http://127.0.0.1:{self.port}/mcp"

    def configure(self, *, require=True, headers=None):
        entry = {"url": self.url, "require_per_run_auth": require}
        if headers:
            entry["headers"] = headers
        self.make_config({"unifi": entry})

    def test_per_user_discovery_identity_and_ephemeral_sessions(self):
        self.configure()
        manager = get_mcp_manager()
        ana = manager.open_run_scope(
            {"unifi": {"headers": {"Authorization": "Bearer ana-token"}}},
            user_dir=str(self.user_dir), connect_timeout=10,
            strict_required=True,
        )
        ben = manager.open_run_scope(
            {"unifi": {"headers": {"Authorization": "Bearer ben-token"}}},
            user_dir=str(self.user_dir), connect_timeout=10,
            strict_required=True,
        )
        self.addCleanup(ana.close)
        self.addCleanup(ben.close)
        try:
            ana_tools = {spec.name for spec in ana.discovery.specs}
            ben_tools = {spec.name for spec in ben.discovery.specs}
            self.assertIn("mcp__unifi__admin", ana_tools)
            self.assertIn("mcp__unifi__whoami", ana_tools)
            self.assertEqual(ben_tools, {"mcp__unifi__read"})

            whoami = next(
                spec.handler for spec in ana.discovery.specs
                if spec.name == "mcp__unifi__whoami"
            )
            read = next(
                spec.handler for spec in ben.discovery.specs
                if spec.name == "mcp__unifi__read"
            )
            # The token is redacted from tool output before it can reach
            # model history, SSE, or run logs.
            self.assertEqual(whoami(), "********")
            self.assertEqual(read(), "read-ok")

            # Per-user sessions are never inserted into the global pool.
            for scope in (ana, ben):
                for entry in scope.entries.values():
                    self.assertNotIn(entry.fingerprint, manager._sessions)
        finally:
            ana.close()
            ben.close()
        # Close is idempotent.
        ana.close()
        ben.close()

    def test_short_per_run_header_values_do_not_corrupt_tool_output(self):
        self.configure()
        scope = get_mcp_manager().open_run_scope(
            {"unifi": {"headers": {
                "Authorization": "Bearer ana-token",
                "Workspace-Id": "1",
            }}},
            user_dir=str(self.user_dir), connect_timeout=10,
            strict_required=True,
        )
        self.addCleanup(scope.close)
        handlers = {spec.name: spec.handler for spec in scope.discovery.specs}

        self.assertEqual(
            handlers["mcp__unifi__workflows"](),
            "workspace 1: id 4c281496-11aa, 12 items",
        )
        # The credential sent in the same run is still redacted.
        self.assertEqual(handlers["mcp__unifi__whoami"](), "********")

    def test_required_auth_fails_closed_without_static_fallback(self):
        self.configure(
            require=True,
            headers={"Authorization": "Bearer default-token"},
        )
        manager = get_mcp_manager()
        with self.assertRaises(McpConfigError):
            manager.open_run_scope(
                {}, user_dir=str(self.user_dir), connect_timeout=10,
                strict_required=True,
            )
        scope = manager.open_run_scope(
            {}, user_dir=str(self.user_dir), connect_timeout=10,
            strict_required=False,
        )
        self.addCleanup(scope.close)
        self.assertEqual(scope.discovery.specs, [])
        status = scope.discovery.server_status("unifi")
        self.assertIsNotNone(status)
        self.assertEqual(status.status, "error")
        self.assertIn("requires per-run authentication", status.error)
        self.assertEqual(manager._sessions, {})

    def test_optional_auth_uses_user_or_default_without_failure_fallback(self):
        self.configure(
            require=False,
            headers={"Authorization": "Bearer ana-token"},
        )
        manager = get_mcp_manager()

        default_scope = manager.open_run_scope(
            {}, user_dir=str(self.user_dir), connect_timeout=10,
            strict_required=True,
        )
        self.addCleanup(default_scope.close)
        self.assertIn(
            "mcp__unifi__admin",
            {spec.name for spec in default_scope.discovery.specs},
        )

        ben_scope = manager.open_run_scope(
            {"unifi": {"headers": {"Authorization": "Bearer ben-token"}}},
            user_dir=str(self.user_dir), connect_timeout=10,
            strict_required=True,
        )
        self.addCleanup(ben_scope.close)
        self.assertEqual(
            {spec.name for spec in ben_scope.discovery.specs},
            {"mcp__unifi__read"},
        )

        # A rejected user credential must not fall back to the configured
        # default credentials.
        with self.assertRaises(McpConfigError) as caught:
            manager.open_run_scope(
                {"unifi": {"headers": {"Authorization": "Bearer bad-token"}}},
                user_dir=str(self.user_dir), connect_timeout=10,
                strict_required=True,
            )
        self.assertNotIn("bad-token", str(caught.exception))

    def test_scope_auth_shape_can_be_reused_for_reload(self):
        self.configure()
        manager = get_mcp_manager()
        scope = manager.open_run_scope(
            {"unifi": {"headers": {"Authorization": "Bearer ana-token"}}},
            user_dir=str(self.user_dir), connect_timeout=10,
            strict_required=True,
        )
        self.addCleanup(scope.close)
        reopened = manager.open_run_scope(
            scope.auth_overrides,
            user_dir=str(self.user_dir),
            connect_timeout=10,
            strict_required=scope.strict_required,
        )
        self.addCleanup(reopened.close)
        self.assertIn(
            "mcp__unifi__admin",
            {spec.name for spec in reopened.discovery.specs},
        )

    def test_required_auth_does_not_merge_static_headers(self):
        self.configure(
            require=True,
            headers={"Authorization": "Bearer default-token"},
        )
        scope = get_mcp_manager().open_run_scope(
            {"unifi": {"headers": {"X-User": "ana"}}},
            user_dir=str(self.user_dir), connect_timeout=10,
            strict_required=True,
        )
        self.addCleanup(scope.close)
        # The static Authorization header is not inherited when the server
        # requires per-run auth, so the MCP server sees no credentials.
        self.assertEqual(scope.discovery.specs, [])

    def test_auth_overrides_validate_server_and_transport(self):
        self.configure()
        manager = get_mcp_manager()
        with self.assertRaises(McpConfigError):
            manager.open_run_scope(
                {"missing": {"headers": {"Authorization": "Bearer x"}}},
                user_dir=str(self.user_dir), connect_timeout=10,
            )
        with self.assertRaises(McpConfigError):
            manager.open_run_scope(
                {"unifi": {"headers": {}}},
                user_dir=str(self.user_dir), connect_timeout=10,
            )
        self.make_config({"local": self.fake_server_entry()})
        with self.assertRaises(McpConfigError):
            manager.open_run_scope(
                {"local": {"headers": {"Authorization": "Bearer x"}}},
                user_dir=str(self.user_dir), connect_timeout=10,
            )

    def test_api_run_uses_per_user_tools_and_never_logs_tokens(self):
        self.configure()
        profiles = Path(self.tmp.name) / "profiles.json"
        profiles.write_text(json.dumps({
            "default_profile": "test",
            "profiles": {
                "test": {
                    "provider": "ollama",
                    "model": "test-model",
                    "base_url": "http://localhost:11434",
                }
            },
        }))
        env = {
            "PYAGENT_USER_DIR": str(self.user_dir),
            "PYAGENT_MODEL_PROFILES_PATH": str(profiles),
            "PYAGENT_SYSTEM_PROMPT_PATH": str(Path(self.tmp.name) / "system.txt"),
            "PYAGENT_USER_TOOLS_ENABLED": "off",
            "PYAGENT_LOGGING": "on",
        }
        ana_token = "ana-secret-token-123"
        ben_token = "ben-secret-token-456"

        class FakeModel:
            instances = []

            def __init__(self):
                self.calls = 0
                self.seen_tools = []
                self.profile = None
                FakeModel.instances.append(self)

            def chat_stream(self, messages, tools=None):
                self.calls += 1
                names = [tool["function"]["name"] for tool in (tools or [])]
                self.seen_tools.append(names)
                if self.calls == 1:
                    yield {
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "mcp__unifi__read",
                                "arguments": {},
                            },
                        }]
                    }
                else:
                    yield {"content": "done"}

            def close(self):
                pass

        def build(profile, **kwargs):
            model = FakeModel()
            model.profile = profile
            return model

        from fastapi.testclient import TestClient
        from pyagent.api import create_app

        with mock.patch.dict(os.environ, env, clear=True), mock.patch(
            "pyagent.agent.build_chat_client", side_effect=build
        ):
            FakeModel.instances.clear()
            client = TestClient(create_app())
            ana_response = client.post("/run", json={
                "message": "hi",
                "mcp_auth": {"unifi": {"headers": {
                    "Authorization": f"Bearer {ana_token}",
                }}},
            })
            ben_response = client.post("/run", json={
                "message": "hi",
                "mcp_auth": {"unifi": {"headers": {
                    "Authorization": f"Bearer {ben_token}",
                }}},
            })
            missing = client.post("/run", json={"message": "hi"})

        self.assertEqual(ana_response.status_code, 200, ana_response.text)
        self.assertEqual(ben_response.status_code, 200, ben_response.text)
        self.assertEqual(missing.status_code, 400)
        self.assertEqual(len(FakeModel.instances), 2)
        self.assertIn(
            "mcp__unifi__admin", FakeModel.instances[0].seen_tools[0])
        self.assertNotIn(
            "mcp__unifi__admin", FakeModel.instances[1].seen_tools[0])
        self.assertIn(
            "mcp__unifi__read", FakeModel.instances[1].seen_tools[0])
        for text in (ana_response.text, ben_response.text):
            self.assertNotIn(ana_token, text)
            self.assertNotIn(ben_token, text)
        for log_path in (self.user_dir / "logs").glob("*.jsonl"):
            text = log_path.read_text()
            self.assertNotIn(ana_token, text)
            self.assertNotIn(ben_token, text)

    def test_all_four_run_routes_accept_per_run_auth(self):
        self.configure()
        profiles = Path(self.tmp.name) / "profiles.json"
        profiles.write_text(json.dumps({
            "default_profile": "test",
            "profiles": {
                "test": {
                    "provider": "ollama",
                    "model": "test-model",
                    "base_url": "http://localhost:11434",
                }
            },
        }))
        from pyagent.agent_definitions import AgentDefinitionStore
        AgentDefinitionStore(self.user_dir).create({
            "name": "unifi-bot",
            "tools": ["mcp__unifi__*"],
            "workspace": str(self.tmp.name),
        })
        env = {
            "PYAGENT_USER_DIR": str(self.user_dir),
            "PYAGENT_MODEL_PROFILES_PATH": str(profiles),
            "PYAGENT_SYSTEM_PROMPT_PATH": str(Path(self.tmp.name) / "system.txt"),
            "PYAGENT_USER_TOOLS_ENABLED": "off",
        }
        token = "route-secret-token-789"

        class FakeModel:
            def __init__(self):
                self.profile = None

            def chat_stream(self, messages, tools=None):
                yield {"content": "done"}

            def close(self):
                pass

        def build(profile, **kwargs):
            model = FakeModel()
            model.profile = profile
            return model

        from fastapi.testclient import TestClient
        from pyagent.api import create_app

        auth = {"unifi": {"headers": {"Authorization": f"Bearer {token}"}}}
        with mock.patch.dict(os.environ, env, clear=True), mock.patch(
            "pyagent.agent.build_chat_client", side_effect=build
        ):
            client = TestClient(create_app())
            for path in (
                "/run",
                "/run/stream",
                "/agents/unifi-bot/run",
                "/agents/unifi-bot/run/stream",
            ):
                with self.subTest(path=path):
                    response = client.post(path, json={
                        "message": "hi",
                        "mcp_auth": auth,
                    })
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertNotIn(token, response.text)

    def test_mcp_auth_is_independent_of_server_api_key(self):
        self.configure()
        profiles = Path(self.tmp.name) / "profiles.json"
        profiles.write_text(json.dumps({
            "default_profile": "test",
            "profiles": {
                "test": {
                    "provider": "ollama",
                    "model": "test-model",
                    "base_url": "http://localhost:11434",
                }
            },
        }))
        env = {
            "PYAGENT_USER_DIR": str(self.user_dir),
            "PYAGENT_MODEL_PROFILES_PATH": str(profiles),
            "PYAGENT_SYSTEM_PROMPT_PATH": str(Path(self.tmp.name) / "system.txt"),
            "PYAGENT_USER_TOOLS_ENABLED": "off",
            "PYAGENT_SERVER_API_KEY": "server-secret",
        }

        class FakeModel:
            def __init__(self):
                self.profile = None

            def chat_stream(self, messages, tools=None):
                yield {"content": "done"}

            def close(self):
                pass

        def build(profile, **kwargs):
            model = FakeModel()
            model.profile = profile
            return model

        from fastapi.testclient import TestClient
        from pyagent.api import create_app

        body = {
            "message": "hi",
            "mcp_auth": {"unifi": {"headers": {
                "Authorization": "Bearer user-token"}}},
        }
        with mock.patch.dict(os.environ, env, clear=True), mock.patch(
            "pyagent.agent.build_chat_client", side_effect=build
        ):
            client = TestClient(create_app())
            unauthenticated = client.post("/run", json=body)
            authenticated = client.post(
                "/run",
                json=body,
                headers={"Authorization": "Bearer server-secret"},
            )
        self.assertEqual(unauthenticated.status_code, 401)
        self.assertEqual(authenticated.status_code, 200, authenticated.text)

    def test_concurrent_api_runs_keep_user_identity_isolated(self):
        from concurrent.futures import ThreadPoolExecutor
        import threading

        self.configure()
        profiles = Path(self.tmp.name) / "profiles.json"
        profiles.write_text(json.dumps({
            "default_profile": "test",
            "profiles": {
                "test": {
                    "provider": "ollama",
                    "model": "test-model",
                    "base_url": "http://localhost:11434",
                }
            },
        }))
        env = {
            "PYAGENT_USER_DIR": str(self.user_dir),
            "PYAGENT_MODEL_PROFILES_PATH": str(profiles),
            "PYAGENT_SYSTEM_PROMPT_PATH": str(Path(self.tmp.name) / "system.txt"),
            "PYAGENT_USER_TOOLS_ENABLED": "off",
        }
        ana_token = "ana-concurrent-token"
        ben_token = "ben-concurrent-token"

        class FakeModel:
            def __init__(self):
                self.calls = 0
                self.profile = None

            def chat_stream(self, messages, tools=None):
                self.calls += 1
                if self.calls == 1:
                    yield {
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "mcp__unifi__read",
                                "arguments": {},
                            },
                        }]
                    }
                else:
                    yield {"content": "done"}

            def close(self):
                pass

        def build(profile, **kwargs):
            model = FakeModel()
            model.profile = profile
            return model

        from fastapi.testclient import TestClient
        from pyagent.api import create_app

        UserServer = type(self).user_server_class
        barrier = threading.Barrier(2)

        def run_as(token):
            client = TestClient(create_app())
            barrier.wait(timeout=10)
            return client.post("/run", json={
                "message": "hi",
                "mcp_auth": {"unifi": {"headers": {
                    "Authorization": f"Bearer {token}",
                }}},
            })

        with mock.patch.dict(os.environ, env, clear=True), mock.patch(
            "pyagent.agent.build_chat_client", side_effect=build
        ):
            UserServer.seen_tokens.clear()
            with ThreadPoolExecutor(max_workers=2) as pool:
                ana_future = pool.submit(run_as, ana_token)
                ben_future = pool.submit(run_as, ben_token)
                ana_response = ana_future.result(timeout=30)
                ben_response = ben_future.result(timeout=30)

        self.assertEqual(ana_response.status_code, 200, ana_response.text)
        self.assertEqual(ben_response.status_code, 200, ben_response.text)
        self.assertEqual(
            set(UserServer.seen_tokens),
            {f"Bearer {ana_token}", f"Bearer {ben_token}"},
        )
        for response in (ana_response, ben_response):
            self.assertNotIn(ana_token, response.text)
            self.assertNotIn(ben_token, response.text)

    def test_named_agent_uses_per_user_tool_visibility(self):
        self.configure()
        profiles = Path(self.tmp.name) / "profiles.json"
        profiles.write_text(json.dumps({
            "default_profile": "test",
            "profiles": {
                "test": {
                    "provider": "ollama",
                    "model": "test-model",
                    "base_url": "http://localhost:11434",
                }
            },
        }))
        from pyagent.agent_definitions import (
            AgentDefinitionError,
            AgentDefinitionStore,
            build_agent_from_definition,
        )
        from pyagent.config import AppConfig

        store = AgentDefinitionStore(self.user_dir)
        store.create({
            "name": "unifi-bot",
            "tools": ["mcp__unifi__*"],
            "workspace": str(self.tmp.name),
        })
        store.create({
            "name": "admin-bot",
            "tools": ["mcp__unifi__admin"],
            "workspace": str(self.tmp.name),
        })
        config = AppConfig(
            user_dir=str(self.user_dir),
            model_profiles_path=str(profiles),
            system_prompt_path=str(Path(self.tmp.name) / "system.txt"),
            mcp_connect_timeout=10.0,
        )
        ana_auth = {"unifi": {"headers": {
            "Authorization": "Bearer ana-token"}}}
        ben_auth = {"unifi": {"headers": {
            "Authorization": "Bearer ben-token"}}}

        ana, _definition, ana_validation = build_agent_from_definition(
            "unifi-bot", config=config, mcp_auth=ana_auth,
            strict_mcp_auth=True)
        try:
            self.assertTrue(ana_validation.valid, ana_validation.errors)
            self.assertIn("mcp__unifi__admin", ana.tool_registry.names())
        finally:
            ana.close()

        ben, _definition, ben_validation = build_agent_from_definition(
            "unifi-bot", config=config, mcp_auth=ben_auth,
            strict_mcp_auth=True)
        try:
            self.assertTrue(ben_validation.valid, ben_validation.errors)
            self.assertEqual(
                set(ben.tool_registry.names()), {"mcp__unifi__read"})
        finally:
            ben.close()

        with self.assertRaises(AgentDefinitionError):
            build_agent_from_definition(
                "admin-bot", config=config, mcp_auth=ben_auth,
                strict_mcp_auth=True)

    def test_agent_validation_endpoint_uses_per_user_auth(self):
        self.configure()
        profiles = Path(self.tmp.name) / "profiles.json"
        profiles.write_text(json.dumps({
            "default_profile": "test",
            "profiles": {
                "test": {
                    "provider": "ollama",
                    "model": "test-model",
                    "base_url": "http://localhost:11434",
                }
            },
        }))
        from pyagent.agent_definitions import AgentDefinitionStore
        AgentDefinitionStore(self.user_dir).create({
            "name": "unifi-bot",
            "tools": ["mcp__unifi__*"],
            "workspace": str(self.tmp.name),
        })
        env = {
            "PYAGENT_USER_DIR": str(self.user_dir),
            "PYAGENT_MODEL_PROFILES_PATH": str(profiles),
            "PYAGENT_SYSTEM_PROMPT_PATH": str(Path(self.tmp.name) / "system.txt"),
            "PYAGENT_USER_TOOLS_ENABLED": "off",
        }
        from fastapi.testclient import TestClient
        from pyagent.api import create_app

        with mock.patch.dict(os.environ, env, clear=True):
            client = TestClient(create_app())
            ana = client.post("/agents/unifi-bot/validate", json={
                "mcp_auth": {"unifi": {"headers": {
                    "Authorization": "Bearer ana-token"}}},
            })
            ben = client.post("/agents/unifi-bot/validate", json={
                "mcp_auth": {"unifi": {"headers": {
                    "Authorization": "Bearer ben-token"}}},
            })
        self.assertEqual(ana.status_code, 200, ana.text)
        self.assertEqual(ben.status_code, 200, ben.text)
        self.assertTrue(ana.json()["valid"], ana.text)
        self.assertTrue(ben.json()["valid"], ben.text)
        self.assertIn("mcp__unifi__admin", ana.json()["resolved"]["tools"])
        self.assertEqual(
            ben.json()["resolved"]["tools"], ["mcp__unifi__read"])

    def test_validation_errors_do_not_echo_mcp_secrets(self):
        self.configure()
        from fastapi.testclient import TestClient
        from pyagent.api import create_app

        with mock.patch.dict(os.environ, {
            "PYAGENT_USER_DIR": str(self.user_dir),
        }):
            client = TestClient(create_app())
            response = client.post("/run", json={
                "message": "hi",
                "mcp_auth": {
                    "unifi": {
                        "headers": {
                            "Authorization": {"nested": "super-secret-value"},
                        }
                    }
                },
            })
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("super-secret-value", response.text)

@unittest.skipUnless(MCP_AVAILABLE, "mcp package not installed")
class McpAgentDefinitionValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.user_dir = self.root / "user"
        self.user_dir.mkdir(parents=True)
        self.profiles = self.root / "profiles.json"
        self.profiles.write_text(json.dumps({
            "default_profile": "test",
            "profiles": {
                "test": {"provider": "ollama", "model": "test-model",
                         "base_url": "http://localhost:11434"},
            },
        }))
        self.addCleanup(shutdown_mcp_manager)

    def _definition(self, tools):
        from pyagent.agent_definitions import AgentDefinition

        return AgentDefinition(
            schema_version=1,
            name="test-agent",
            revision=1,
            created_at="2024-01-01T00:00:00+00:00",
            updated_at="2024-01-01T00:00:00+00:00",
            tools=tuple(tools) if tools is not None else None,
            workspace=str(self.root),
        )

    def _validate(self, tools):
        from pyagent.agent_definitions import validate_agent_definition
        from pyagent.config import AppConfig

        config = AppConfig(
            user_dir=str(self.user_dir),
            model_profiles_path=str(self.profiles),
            system_prompt_path=str(self.root / "system.txt"),
            mcp_connect_timeout=10.0,
        )
        return validate_agent_definition(
            self._definition(tools), config=config, cwd=self.root)

    def test_wildcard_expands_to_concrete_tools(self):
        server = write_fake_server(self.root)
        write_config(self.user_dir, {
                     "fake": {"command": sys.executable, "args": [str(server)]}})
        validation = self._validate(["mcp__fake__*"])
        self.assertTrue(validation.valid, validation.errors)
        self.assertEqual(
            sorted(validation.resolved["tools"]),
            ["mcp__fake__add", "mcp__fake__echo", "mcp__fake__fail"],
        )

    def test_unknown_mcp_tool_is_an_error_when_discovery_works(self):
        server = write_fake_server(self.root)
        write_config(self.user_dir, {
                     "fake": {"command": sys.executable, "args": [str(server)]}})
        validation = self._validate(["mcp__fake__nonexistent"])
        self.assertFalse(validation.valid)
        self.assertIn("mcp__fake__nonexistent", " ".join(validation.errors))

    def test_mcp_names_warn_not_error_when_discovery_fails(self):
        from unittest import mock

        with mock.patch(
            "pyagent.mcp_runtime.get_mcp_manager",
            side_effect=RuntimeError("boom"),
        ):
            validation = self._validate(["mcp__anything__tool"])
        self.assertTrue(
            any("Could not discover MCP tools" in w for w in validation.warnings),
            validation.warnings,
        )
        self.assertNotIn(
            "Unknown or disabled tool: mcp__anything__tool",
            validation.errors,
        )


@unittest.skipUnless(MCP_AVAILABLE, "mcp package not installed")
class McpAgentDefinitionBuildTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.user_dir = self.root / "user"
        self.user_dir.mkdir(parents=True)
        self.profiles = self.root / "profiles.json"
        self.profiles.write_text(json.dumps({
            "default_profile": "test",
            "profiles": {
                "test": {"provider": "ollama", "model": "test-model",
                         "base_url": "http://localhost:11434"},
            },
        }))
        self.addCleanup(shutdown_mcp_manager)

    def test_wildcard_allowlist_builds_restricted_agent(self):
        from pyagent.agent_definitions import (
            AgentDefinitionStore,
            build_agent_from_definition,
        )
        from pyagent.config import AppConfig

        server = write_fake_server(self.root)
        write_config(self.user_dir, {
                     "fake": {"command": sys.executable, "args": [str(server)]}})
        store = AgentDefinitionStore(self.user_dir)
        store.create({
            "name": "mcp-bot",
            "tools": ["mcp__fake__*"],
            "workspace": str(self.root),
        })
        agent, _definition, validation = build_agent_from_definition(
            "mcp-bot",
            user_dir=self.user_dir,
            config=AppConfig(
                user_dir=str(self.user_dir),
                model_profiles_path=str(self.profiles),
                system_prompt_path=str(self.root / "system.txt"),
                mcp_connect_timeout=10.0,
            ),
        )
        try:
            self.assertTrue(validation.valid, validation.errors)
            names = agent.tool_registry.names()
            self.assertEqual(
                sorted(names), ["mcp__fake__add", "mcp__fake__echo", "mcp__fake__fail"])
            self.assertNotIn("bash", names)
        finally:
            agent.close()
