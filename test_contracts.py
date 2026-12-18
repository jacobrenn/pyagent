"""Executable compatibility contracts for PyAgent's public surfaces.

These tests intentionally focus on stable behavior rather than implementation
details. Fixtures are updated only when a contract change is reviewed under
STABILITY.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest import mock

from test_support import (
    fixture_path,
    load_fixture_json,
    load_fixture_jsonl,
    route_contract,
)


class ParserContractTests(unittest.TestCase):
    def test_cli_parser_surface_matches_reviewed_fixture(self):
        from pyagent.main import _build_parser

        def parser_shape(parser):
            options = set()
            commands = {}
            for action in parser._actions:
                options.update(action.option_strings)
                if isinstance(action, argparse._SubParsersAction):
                    for name, child in action.choices.items():
                        commands[name] = parser_shape(child)
            return {
                "options": sorted(options),
                "commands": {
                    name: commands[name] for name in sorted(commands)
                },
            }

        self.assertEqual(
            parser_shape(_build_parser()),
            load_fixture_json("cli", "parser.json"),
        )

    def test_documented_exit_codes_are_stable(self):
        from pyagent.cli_output import EXIT_ERROR, EXIT_OK, EXIT_USAGE
        from pyagent.main import main

        self.assertEqual((EXIT_OK, EXIT_ERROR, EXIT_USAGE), (0, 1, 2))
        with mock.patch("pyagent.main._dispatch", side_effect=KeyboardInterrupt):
            with self.assertRaises(SystemExit) as caught:
                main(["health"])
        self.assertEqual(caught.exception.code, 130)

    def test_json_envelope_has_stable_keys_and_error_codes(self):
        from test_cli import read_envelope, run_cli

        with tempfile.TemporaryDirectory() as user_dir:
            code, stdout, stderr = run_cli(
                ["health", "--json"], user_dir=user_dir)
            self.assertEqual((code, stderr), (0, ""))
            self.assertEqual(
                set(read_envelope(stdout)), {"ok", "command", "data"})

            code, stdout, stderr = run_cli(
                ["prompts", "show", "missing", "--json"],
                user_dir=user_dir,
            )
            self.assertEqual((code, stderr), (1, ""))
            payload = read_envelope(stdout)
            self.assertEqual(set(payload), {"ok", "command", "error"})
            self.assertEqual(set(payload["error"]), {"code", "message"})
            self.assertRegex(payload["error"]["code"], r"^[a-z][a-z0-9_]*$")


class ApiContractTests(unittest.TestCase):
    def test_route_surface_matches_reviewed_fixture(self):
        from pyagent.api import create_app

        key = lambda item: (item["path"], item["methods"])
        self.assertEqual(
            sorted(route_contract(create_app()), key=key),
            sorted(load_fixture_json("api", "routes.json"), key=key),
        )

    def test_schema_versions_are_stable(self):
        from pyagent.agent_definitions import AGENT_DEFINITION_SCHEMA_VERSION
        from pyagent.external_tools import CACHE_VERSION
        from pyagent.mcp_config import CONFIG_VERSION
        from pyagent.session_logger import LOG_SCHEMA_VERSION
        from pyagent.streaming import STREAM_SCHEMA_VERSION

        self.assertEqual(AGENT_DEFINITION_SCHEMA_VERSION, 1)
        self.assertEqual(CONFIG_VERSION, 1)
        self.assertEqual(CACHE_VERSION, 1)
        self.assertEqual(LOG_SCHEMA_VERSION, 1)
        self.assertEqual(STREAM_SCHEMA_VERSION, 1)

    def test_required_response_and_request_fields_are_stable(self):
        from pyagent import api

        expected = {
            "ChatRequest": {"message"},
            "ChatResponse": {
                "api_mode", "messages", "model", "profile", "provider",
                "response",
            },
            "AgentDefinitionCreateRequest": {"name"},
            "AgentDefinitionUpdateRequest": set(),
            "AgentDefinitionResponse": {
                "created_at", "name", "revision", "schema_version",
                "updated_at",
            },
            "AgentDefinitionRunRequest": {"message"},
            "SavedRunSummary": {
                "outcome", "prompt_preview", "reason", "resumable", "run_id",
                "timestamp",
            },
            "SavedRunListResponse": {
                "limit", "offset", "runs", "total", "unavailable_count",
            },
            "VersionResponse": {"version"},
            "ProfileCreateRequest": {"model", "name", "provider"},
            "ProfileUpdateRequest": set(),
            "ProfileResponse": {
                "api_mode", "base_url", "model", "name", "provider",
            },
            "McpServerCreateRequest": {"name"},
            "McpServerEntry": {"enabled", "name", "transport"},
            "ToolsResponse": {
                "builtin", "builtin_tools_enabled", "external", "files",
                "runner", "tools_enabled", "user_dir", "user_tools_enabled",
            },
            "SkillsResponse": {"cwd", "skills", "user_dir"},
        }
        for model_name, required in expected.items():
            with self.subTest(model=model_name):
                model = getattr(api, model_name)
                actual = {
                    name for name, field in model.model_fields.items()
                    if field.is_required()
                }
                self.assertEqual(actual, required)

    def test_write_models_reject_unknown_fields(self):
        from pyagent.api import (
            AgentDefinitionCreateRequest,
            AgentDefinitionRunRequest,
            AgentDefinitionUpdateRequest,
            AgentDefinitionValidateRequest,
            McpServerCreateRequest,
            McpServerRequest,
            ProfileCreateRequest,
            ProfileUpdateRequest,
        )

        for model in (
            AgentDefinitionCreateRequest,
            AgentDefinitionRunRequest,
            AgentDefinitionUpdateRequest,
            AgentDefinitionValidateRequest,
            McpServerCreateRequest,
            McpServerRequest,
            ProfileCreateRequest,
            ProfileUpdateRequest,
        ):
            with self.subTest(model=model.__name__):
                self.assertEqual(model.model_config.get("extra"), "forbid")

    def test_client_defaults_for_pre_optional_field_servers(self):
        from pyagent.client import PyAgentClient

        payload = {
            "response": "Hello",
            "profile": "local",
            "provider": "ollama",
            "model": "test-model",
            "messages": [{"role": "assistant", "content": "Hello"}],
            "future_additive_field": {"ignored": True},
        }
        client = PyAgentClient("http://example.invalid")
        with mock.patch.object(client, "_request_json", return_value=payload):
            result = client.run("Hi")

        self.assertEqual(result.api_mode, "chat_completions")
        self.assertIsNone(result.run_id)
        self.assertIsNone(result.parent_run_id)
        self.assertFalse(result.log_saved)
        self.assertEqual(result.warnings, [])
        self.assertEqual(result.context_files, [])
        self.assertEqual(result.generation, {})
        self.assertEqual(result.thinking, "")

    def test_client_does_not_treat_truthy_log_saved_values_as_true(self):
        from pyagent.client import PyAgentClient

        base = {
            "response": "Hello",
            "profile": "local",
            "provider": "ollama",
            "model": "test-model",
            "messages": [],
            "log_saved": "true",
        }
        client = PyAgentClient("http://example.invalid")
        with mock.patch.object(client, "_request_json", return_value=base):
            self.assertFalse(client.run("Hi").log_saved)


class ExtensionContractTests(unittest.TestCase):
    def agent(self, handler):
        from pyagent.agent import Agent
        from pyagent.config import AppConfig
        from pyagent.tools import ToolRegistry, ToolSpec

        class Client:
            calls = 0

            def chat_stream(self, messages, tools=None):
                Client.calls += 1
                if Client.calls == 1:
                    yield {"tool_calls": [
                        {"id": "c1", "function": {"name": "ask", "arguments": {}}}]}
                else:
                    yield {"content": "after the tool"}

            def close(self):
                pass

        ask = ToolSpec("ask", "Ask the user.", {
                       "type": "object", "properties": {}}, lambda: "asked")
        agent = Agent(config=AppConfig(max_iterations=3),
                      tool_registry=ToolRegistry([ask]))
        agent.client = Client()
        agent.bus.on("tool_result", handler)
        return agent, Client

    def test_tool_result_return_fields_keep_their_meaning(self):
        agent, client = self.agent(
            lambda payload, ctx: {"content": "rewritten", "is_error": True})

        events = list(agent.run("Hi"))

        result = next(e for e in events if e["type"] == "tool_result")
        self.assertEqual(result["result"], "rewritten")
        self.assertTrue(result["is_error"])
        self.assertEqual(client.calls, 2)
        self.assertEqual(
            events[-1], {"type": "assistant_done", "content": "after the tool"})

    def test_tool_result_end_run_ends_with_the_ordinary_terminal_events(self):
        import asyncio

        from pyagent.streaming import stream_agent_sse
        from test_support import decode_sse_frames

        agent, client = self.agent(lambda payload, ctx: {"end_run": True})
        events = list(agent.run("Hi"))
        self.assertEqual(client.calls, 1)
        self.assertEqual(events[-1], {"type": "assistant_done", "content": ""})

        agent, client = self.agent(lambda payload, ctx: {"end_run": True})

        async def collect():
            return [frame async for frame in stream_agent_sse(
                agent, "Hi", start_data={},
                completion_data=lambda response: {"response": response},
            )]

        stream, _comments = decode_sse_frames(asyncio.run(collect()))
        self.assertEqual(client.calls, 1)
        self.assertEqual(
            [event["type"] for event in stream],
            ["start", "assistant_start", "tool_call", "tool_result", "done"],
        )
        self.assertEqual(stream[-1]["response"], "")


class FormatFixtureTests(unittest.TestCase):
    def test_profile_fixture_round_trip_and_secret_safe_view(self):
        from pyagent.model_profiles import load_profile_store
        from pyagent.profile_views import profile_to_dict

        path = fixture_path("profiles", "openai_responses.json")
        store = load_profile_store(str(path))
        profile = store.get("remote-responses")
        self.assertEqual(profile.resolved_api_mode(), "responses")
        self.assertEqual(profile.thinking, "high")
        self.assertEqual(profile.generation["max_tokens"], -1)

        visible = profile_to_dict(profile, store.default_profile)
        serialized = json.dumps(visible)
        self.assertTrue(visible["has_inline_api_key"])
        self.assertEqual(visible["headers"], {"X-Project": "pyagent-contract"})
        self.assertEqual(visible["redacted_headers"], ["Authorization"])
        for canary in (
            "inline-secret-canary",
            "header-secret-canary",
            "transport-secret-canary",
        ):
            self.assertNotIn(canary, serialized)

    def test_agent_definition_fixture_round_trip_and_future_version(self):
        from pyagent.agent_definitions import (
            AgentDefinition,
            AgentDefinitionError,
        )

        payload = load_fixture_json("agent-definitions", "v1.json")
        definition = AgentDefinition.from_dict(payload)
        self.assertEqual(definition.to_dict(), payload)

        future = {**payload, "schema_version": 2}
        with self.assertRaisesRegex(AgentDefinitionError, "Unsupported"):
            AgentDefinition.from_dict(future)

    def test_mcp_fixture_loads_and_redacts_all_secret_locations(self):
        from pyagent.mcp_config import (
            McpConfigError,
            load_mcp_config,
            redacted_server_dict,
        )

        config = load_mcp_config(fixture_path("mcp", "v1.json"))
        docs = config.get("docs")
        self.assertEqual(docs.transport, "http")
        self.assertFalse(config.get("local").enabled)

        serialized = json.dumps({
            name: redacted_server_dict(config.get(name))
            for name in ("docs", "local")
        })
        for canary in (
            "url-secret-canary",
            "query-secret-canary",
            "mcp-header-secret-canary",
            "mcp-env-secret-canary",
        ):
            self.assertNotIn(canary, serialized)

        future = load_fixture_json("mcp", "v1.json")
        future["version"] = 2
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mcp.json"
            path.write_text(json.dumps(future), encoding="utf-8")
            with self.assertRaisesRegex(
                McpConfigError, "unsupported config version"
            ):
                load_mcp_config(path)

    def test_external_tool_manifest_and_cache_versions(self):
        from pyagent.external_tools import (
            ExternalToolManifest,
            _load_cache,
        )

        payload = load_fixture_json("external-tools", "manifest_v1.json")
        manifest = ExternalToolManifest.from_describe_payload(
            payload, Path("/tmp/example_tool.py"))
        self.assertEqual(manifest.name, "example_tool")
        self.assertEqual(manifest.version, "1")

        default_version = ExternalToolManifest.from_describe_payload(
            {key: value for key, value in payload.items() if key != "version"},
            Path("/tmp/example_tool.py"),
        )
        self.assertEqual(default_version.version, "1")
        with self.assertRaisesRegex(ValueError, "parameters"):
            ExternalToolManifest.from_describe_payload(
                {**payload, "parameters": ["not-an-object"]},
                Path("/tmp/example_tool.py"),
            )

        self.assertIn(
            "fixture-key",
            _load_cache(fixture_path("external-tools", "cache_v1.json")),
        )
        self.assertEqual(
            _load_cache(fixture_path("external-tools", "cache_v2_future.json")),
            {},
        )

    def test_completed_run_log_fixture_is_resumable_and_immutable(self):
        from pyagent.session_store import SessionError, SessionStore

        with tempfile.TemporaryDirectory() as tmp:
            user_dir = Path(tmp)
            logs = user_dir / "logs"
            logs.mkdir()
            target = logs / (
                "run-2026-01-01T00-00-02Z-"
                "12345678-1234-5678-1234-567812345678.jsonl"
            )
            target.write_bytes(
                fixture_path("run-logs", "v1_completed.jsonl").read_bytes())
            before = target.read_bytes()

            store = SessionStore(user_dir)
            saved = store.load("12345678-1234-5678-1234-567812345678")
            self.assertTrue(saved.resumable)
            self.assertEqual(saved.messages[-1]["content"], "Looks good")
            self.assertEqual(target.read_bytes(), before)

            records = load_fixture_jsonl("run-logs", "v1_completed.jsonl")
            records[0]["schema_version"] = 2
            target.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(SessionError, "Unsupported"):
                store.load("12345678-1234-5678-1234-567812345678")

    def test_dependency_manifests_do_not_drift(self):
        def canonical(name):
            return re.sub(r"[-_.]+", "-", name).lower()

        def requirement_name(line):
            stripped = line.strip().strip("\"'")
            if not stripped or stripped.startswith("#"):
                return None
            match = re.match(r"([A-Za-z0-9_.-]+)", stripped)
            return canonical(match.group(1)) if match else None

        pyproject = Path("pyproject.toml").read_text(encoding="utf-8")
        block = re.search(r"^dependencies\s*=\s*\[(.*?)^\]", pyproject,
                          flags=re.MULTILINE | re.DOTALL)
        self.assertIsNotNone(block)
        project_names = {
            name for name in (
                requirement_name(line)
                for line in block.group(1).splitlines()
            ) if name
        }
        requirements = {
            name for name in (
                requirement_name(line)
                for line in Path("requirements.txt").read_text(
                    encoding="utf-8").splitlines()
            ) if name
        }
        self.assertEqual(project_names, requirements)
        self.assertIn("httpx", project_names)

    def test_api_dependencies_stay_in_the_optional_extra(self):
        pyproject = Path("pyproject.toml").read_text(encoding="utf-8")
        core_block = re.search(
            r"^dependencies\s*=\s*\[(.*?)^\]",
            pyproject,
            flags=re.MULTILINE | re.DOTALL,
        )
        api_block = re.search(
            r"^api\s*=\s*\[(.*?)^\]",
            pyproject,
            flags=re.MULTILINE | re.DOTALL,
        )
        self.assertIsNotNone(core_block)
        self.assertIsNotNone(api_block)
        core = core_block.group(1).lower()
        api = api_block.group(1).lower()
        for package in ("fastapi", "uvicorn", "python-multipart"):
            with self.subTest(package=package):
                self.assertIn(package, api)
                self.assertNotIn(package, core)

    def test_packaged_web_index_references_existing_assets(self):
        index = Path("pyagent/webui/dist/index.html")
        self.assertTrue(index.is_file())
        references = re.findall(
            r'(?:src|href)="(/ui/[^"]+)"', index.read_text(encoding="utf-8"))
        self.assertTrue(references)
        web_root = Path("pyagent/webui/dist")
        for reference in references:
            with self.subTest(reference=reference):
                self.assertTrue((web_root / reference.removeprefix("/ui/")).is_file())


if __name__ == "__main__":
    unittest.main()
