"""Tests for the normalized `generation` (sampling) parameter layer.

Covers validation/normalization, per-key merge precedence, per-backend
filtering, backend payload mapping, profile/agent-definition round-trips,
CLI handling, the TUI slash command, and the API run-override hook.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import pyagent.commands as commands
from pyagent.generation import (
    KNOWN_GENERATION_KEYS,
    GenerationError,
    backend_for,
    build_options_payload,
    format_generation,
    merge_generation,
    normalize_generation,
    resolve_generation,
)
from pyagent.llm_client import OpenAICompatibleClient, OpenAIResponsesClient, build_chat_client
from pyagent.model_profiles import (
    ModelProfile,
    load_profile_store,
    normalize_model_profile,
    save_profile_store,
    ProfileStore,
)


class NormalizeTests(unittest.TestCase):
    def test_all_known_keys_round_trip(self) -> None:
        values = normalize_generation({
            "temperature": 0.2,
            "top_p": 0.9,
            "top_k": 40,
            "max_tokens": 2048,
            "seed": 42,
            "frequency_penalty": 0.1,
            "presence_penalty": -0.1,
            "stop": ["\n\n"],
            "extra": {"min_p": 0.05},
        })
        self.assertEqual(values["temperature"], 0.2)
        self.assertEqual(values["top_k"], 40)
        self.assertEqual(values["max_tokens"], 2048)
        self.assertEqual(values["stop"], ["\n\n"])
        self.assertEqual(values["extra"], {"min_p": 0.05})

    def test_none_and_missing_keys_yield_empty_object(self) -> None:
        self.assertEqual(normalize_generation(None), {})
        self.assertEqual(normalize_generation({}), {})

    def test_temperature_accepts_int_and_coerces_to_float(self) -> None:
        self.assertEqual(normalize_generation(
            {"temperature": 1})["temperature"], 1.0)

    def test_integral_float_coerces_for_int_keys(self) -> None:
        self.assertEqual(normalize_generation({"top_k": 40.0})["top_k"], 40)

    def test_stop_accepts_single_string(self) -> None:
        self.assertEqual(normalize_generation(
            {"stop": "END"})["stop"], ["END"])

    def test_max_tokens_minus_one_means_unlimited(self) -> None:
        self.assertEqual(normalize_generation(
            {"max_tokens": -1})["max_tokens"], -1)

    def test_rejects_unknown_keys(self) -> None:
        with self.assertRaises(GenerationError):
            normalize_generation({"temp": 0.5})

    def test_rejects_bool_for_numeric_keys(self) -> None:
        with self.assertRaises(GenerationError):
            normalize_generation({"temperature": True})
        with self.assertRaises(GenerationError):
            normalize_generation({"seed": True})

    def test_rejects_out_of_range_values(self) -> None:
        for payload in ({"temperature": 2.5}, {"temperature": -0.1},
                        {"top_p": 1.1}, {"frequency_penalty": -2.1},
                        {"top_k": -1}, {"max_tokens": -2}):
            with self.subTest(payload=payload), self.assertRaises(GenerationError):
                normalize_generation(payload)

    def test_rejects_reserved_body_keys_in_extra(self) -> None:
        for key in ("model", "messages", "input", "stream", "stream_options",
                    "tools", "instructions", "store", "tool_choice"):
            with self.subTest(key=key), self.assertRaises(GenerationError):
                normalize_generation({"extra": {key: "x"}})

    def test_rejects_known_keys_inside_extra(self) -> None:
        with self.assertRaises(GenerationError):
            normalize_generation({"extra": {"temperature": 0.1}})

    def test_rejects_non_serializable_extra(self) -> None:
        with self.assertRaises(GenerationError):
            normalize_generation({"extra": {"callback": object()}})

    def test_empty_extra_is_dropped(self) -> None:
        self.assertEqual(normalize_generation({"extra": {}}), {})

    def test_null_rejected_for_stored_configs(self) -> None:
        with self.assertRaises(GenerationError):
            normalize_generation({"temperature": None})

    def test_null_allowed_in_delta_layers(self) -> None:
        delta = normalize_generation({"temperature": None}, allow_nulls=True)
        self.assertIsNone(delta["temperature"])

    def test_stop_list_validation(self) -> None:
        with self.assertRaises(GenerationError):
            normalize_generation({"stop": ["", "x"]})
        with self.assertRaises(GenerationError):
            normalize_generation({"stop": ["a", "b", "c", "d", "e"]})
        with self.assertRaises(GenerationError):
            normalize_generation({"stop": 42})

    def test_known_keys_match_expected_surface(self) -> None:
        self.assertEqual(
            set(KNOWN_GENERATION_KEYS),
            {"temperature", "top_p", "top_k", "max_tokens", "seed",
             "frequency_penalty", "presence_penalty", "stop", "extra"},
        )


class MergeTests(unittest.TestCase):
    def test_precedence_profile_agent_session(self) -> None:
        merged, sources = merge_generation(
            ("profile", {"temperature": 0.9, "top_p": 0.9, "seed": 1}),
            ("agent", {"temperature": 0.5}),
            ("session", {"top_p": 0.1}),
        )
        self.assertEqual(merged, {"temperature": 0.5, "top_p": 0.1, "seed": 1})
        self.assertEqual(
            sources,
            {"temperature": "agent", "top_p": "session", "seed": "profile"},
        )

    def test_null_deletes_lower_layer_keys(self) -> None:
        merged, _ = merge_generation(
            ("profile", {"temperature": 0.9, "seed": 7}),
            ("session", {"temperature": None}),
        )
        self.assertEqual(merged, {"seed": 7})

    def test_extra_merges_per_key_with_null_deletion(self) -> None:
        merged, sources = merge_generation(
            ("profile", {"extra": {"min_p": 0.05, "keep": "a"}}),
            ("agent", {"extra": {"min_p": None, "repeat_penalty": 1.1}}),
        )
        self.assertEqual(
            merged, {"extra": {"keep": "a", "repeat_penalty": 1.1}})
        self.assertEqual(sources["extra.keep"], "profile")
        self.assertEqual(sources["extra.repeat_penalty"], "agent")

    def test_extra_drops_when_fully_deleted(self) -> None:
        merged, _ = merge_generation(
            ("profile", {"extra": {"min_p": 0.05}}),
            ("session", {"extra": {"min_p": None}}),
        )
        self.assertEqual(merged, {})


class ResolveTests(unittest.TestCase):
    def test_backend_for_mapping(self) -> None:
        self.assertEqual(backend_for("ollama", "chat_completions"), "ollama")
        self.assertEqual(backend_for("openai_compatible",
                         "chat_completions"), "chat_completions")
        self.assertEqual(backend_for(
            "openai_compatible", "responses"), "responses")
        self.assertEqual(backend_for("openai", "responses"), "responses")

    def test_ollama_supports_top_k_but_not_penalties(self) -> None:
        resolved = resolve_generation(
            profile={"top_k": 40, "frequency_penalty": 0.5,
                     "presence_penalty": 0.5},
            backend="ollama",
        )
        self.assertEqual(resolved.values, {"top_k": 40})
        self.assertEqual(len(resolved.warnings), 2)

    def test_chat_completions_supports_penalties_and_seed_not_top_k(self) -> None:
        resolved = resolve_generation(
            profile={"seed": 42, "frequency_penalty": 0.1,
                     "top_k": 40, "stop": ["x"]},
            backend="chat_completions",
        )
        self.assertEqual(
            resolved.values,
            {"seed": 42, "frequency_penalty": 0.1, "stop": ["x"]},
        )
        self.assertEqual(len(resolved.warnings), 1)
        self.assertIn("top_k", resolved.warnings[0])

    def test_responses_supports_only_temperature_top_p_max_tokens(self) -> None:
        resolved = resolve_generation(
            profile={
                "temperature": 0.3,
                "top_p": 0.8,
                "max_tokens": 500,
                "seed": 1,
                "stop": ["x"],
                "frequency_penalty": 0.1,
            },
            backend="responses",
        )
        self.assertEqual(
            resolved.values,
            {"temperature": 0.3, "top_p": 0.8, "max_tokens": 500},
        )
        self.assertEqual(len(resolved.warnings), 3)

    def test_sources_pruned_for_dropped_keys(self) -> None:
        resolved = resolve_generation(
            profile={"top_k": 40, "seed": 42},
            backend="responses",
        )
        self.assertNotIn("top_k", resolved.sources)
        self.assertNotIn("seed", resolved.sources)

    def test_invalid_backend_rejected(self) -> None:
        with self.assertRaises(GenerationError):
            resolve_generation(profile={}, backend="nope")


class PayloadTests(unittest.TestCase):
    def test_ollama_always_sends_num_predict_minus_one_when_unset(self) -> None:
        resolved = resolve_generation(backend="ollama")
        self.assertEqual(build_options_payload(resolved),
                         {"options": {"num_predict": -1}})

    def test_ollama_max_tokens_minus_one_is_unlimited(self) -> None:
        resolved = resolve_generation(
            profile={"max_tokens": -1}, backend="ollama")
        self.assertEqual(build_options_payload(resolved)
                         ["options"]["num_predict"], -1)

    def test_ollama_max_tokens_maps_to_num_predict(self) -> None:
        resolved = resolve_generation(
            profile={"max_tokens": 123}, backend="ollama")
        self.assertEqual(build_options_payload(resolved)
                         ["options"]["num_predict"], 123)

    def test_ollama_extra_lands_inside_options(self) -> None:
        resolved = resolve_generation(
            profile={"extra": {"repeat_penalty": 1.1, "min_p": 0.05}},
            backend="ollama",
        )
        options = build_options_payload(resolved)["options"]
        self.assertEqual(options["repeat_penalty"], 1.1)
        self.assertEqual(options["min_p"], 0.05)

    def test_chat_completions_omits_max_tokens_when_unlimited(self) -> None:
        resolved = resolve_generation(
            profile={"temperature": 0.2}, backend="chat_completions")
        payload = build_options_payload(resolved)
        self.assertNotIn("max_tokens", payload)
        self.assertEqual(payload["temperature"], 0.2)

    def test_chat_completions_extra_lands_top_level(self) -> None:
        resolved = resolve_generation(
            profile={"extra": {"min_p": 0.05, "max_completion_tokens": 100}},
            backend="chat_completions",
        )
        payload = build_options_payload(resolved)
        self.assertEqual(payload["min_p"], 0.05)
        self.assertEqual(payload["max_completion_tokens"], 100)

    def test_responses_maps_max_tokens_to_max_output_tokens(self) -> None:
        resolved = resolve_generation(
            profile={"max_tokens": 321}, backend="responses")
        payload = build_options_payload(resolved)
        self.assertEqual(payload, {"max_output_tokens": 321})

    def test_chat_completions_client_sends_generation_fields(self) -> None:
        profile = ModelProfile(
            name="p", provider="openai_compatible", model="gpt-x",
            base_url="https://example.com/v1", api_key="secret",
        )
        client = OpenAICompatibleClient(
            profile=profile,
            generation=resolve_generation(
                profile={"temperature": 0.15, "top_k": 10, "seed": 9},
                backend="chat_completions",
            ),
        )
        captured: dict = {}

        class FakeCompletions:
            def create(self, **kwargs):
                captured.update(kwargs)
                return iter([])

        client._client_factory = lambda **kwargs: SimpleNamespace(
            chat=SimpleNamespace(completions=FakeCompletions()))
        list(client.chat_stream(
            messages=[{"role": "user", "content": "hi"}], tools=None))
        self.assertEqual(captured["temperature"], 0.15)
        self.assertEqual(captured["seed"], 9)
        self.assertNotIn("top_k", captured)

    def test_responses_client_sends_generation_fields(self) -> None:
        profile = ModelProfile(
            name="p", provider="openai_compatible", model="gpt-x",
            base_url="https://example.com/v1", api_key="secret", api_mode="responses",
        )
        client = OpenAIResponsesClient(
            profile=profile,
            generation=resolve_generation(
                profile={"temperature": 0.15, "max_tokens": 77},
                backend="responses",
            ),
        )
        captured: dict = {}

        class FakeResponses:
            def create(self, **kwargs):
                captured.update(kwargs)
                return iter([])

        client._client_factory = lambda **kwargs: SimpleNamespace(
            responses=FakeResponses())
        list(client.chat_stream(
            messages=[{"role": "user", "content": "hi"}], tools=None))
        self.assertEqual(captured["temperature"], 0.15)
        self.assertEqual(captured["max_output_tokens"], 77)
        self.assertNotIn("max_tokens", captured)


class ProfileRoundTripTests(unittest.TestCase):
    def test_profile_generation_persists_to_disk(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "models.json")
            store = ProfileStore(
                path=path,
                default_profile="a",
                profiles={
                    "a": ModelProfile(
                        name="a", provider="ollama", model="m",
                        base_url="http://localhost:11434",
                        generation={"temperature": 0.2,
                                    "extra": {"min_p": 0.05}},
                    ),
                    "b": ModelProfile(
                        name="b", provider="ollama", model="m",
                        base_url="http://localhost:11434",
                    ),
                },
            )
            save_profile_store(store)
            loaded = load_profile_store(path)
            self.assertEqual(
                loaded.get("a").generation,
                {"temperature": 0.2, "extra": {"min_p": 0.05}},
            )
            self.assertEqual(loaded.get("b").generation, {})

    def test_invalid_generation_in_profile_file_fails_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "models.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({
                    "default_profile": "a",
                    "profiles": {
                        "a": {
                            "provider": "ollama",
                            "model": "m",
                            "generation": {"temperature": 99},
                        },
                    },
                }, handle)
            with self.assertRaises(ValueError):
                load_profile_store(path)

    def test_normalize_model_profile_rejects_bad_generation(self) -> None:
        with self.assertRaises(ValueError):
            normalize_model_profile(ModelProfile(
                name="a", provider="ollama", model="m",
                base_url="http://localhost:11434",
                generation={"temperature": "hot"},
            ))


class CompactionTemperatureTests(unittest.TestCase):
    def _compaction_generation_values(self, effective_values):
        from pyagent.agent import Agent
        from pyagent.generation import ResolvedGeneration

        captured: dict = {}
        fake = mock.Mock()
        fake._compaction_client = None
        fake.effective_generation = ResolvedGeneration(
            backend="ollama", values=dict(effective_values), warnings=(), sources={})
        fake.config = SimpleNamespace(compaction_model="", request_timeout=10)
        fake.current_profile.return_value = ModelProfile(
            name="p", provider="ollama", model="m",
            base_url="http://localhost:11434")

        def fake_build(profile, timeout, generation=None):
            captured["generation"] = generation
            return mock.Mock()

        with mock.patch("pyagent.agent.build_chat_client", side_effect=fake_build):
            Agent._get_compaction_client(fake)
        return captured["generation"].values

    def test_compaction_defaults_to_temperature_zero(self) -> None:
        values = self._compaction_generation_values({"top_p": 0.9})
        self.assertEqual(values["temperature"], 0.0)
        self.assertEqual(values["top_p"], 0.9)

    def test_compaction_keeps_explicit_temperature(self) -> None:
        values = self._compaction_generation_values({"temperature": 0.7})
        self.assertEqual(values["temperature"], 0.7)


class AgentDefinitionGenerationTests(unittest.TestCase):
    def test_definition_round_trip_and_clear(self) -> None:
        from pyagent.agent_definitions import (
            AgentDefinitionError,
            AgentDefinitionStore,
        )

        with tempfile.TemporaryDirectory() as tmp:
            store = AgentDefinitionStore(tmp)
            created = store.create({
                "name": "gen-agent",
                "generation": {"temperature": 0.1, "extra": {"min_p": 0.05}},
            })
            self.assertEqual(created.generation, {
                             "temperature": 0.1, "extra": {"min_p": 0.05}})
            fetched = store.get("gen-agent")
            self.assertEqual(fetched.generation, created.generation)
            updated = store.update("gen-agent", {"generation": None})
            self.assertIsNone(updated.generation)
            with self.assertRaises(AgentDefinitionError):
                store.create({"name": "bad-agent", "generation": {"nope": 1}})


class TuiHandlerTests(unittest.TestCase):
    def _app(self, agent):
        app = mock.Mock()
        app.agent = agent
        notes: list[str] = []
        app._add_system_note = notes.append
        app._set_status = lambda *args, **kwargs: None
        app._ready_status = lambda: "ready"
        return app, notes

    def test_set_and_clear_generation_via_handler(self) -> None:
        agent = mock.Mock()
        agent.current_generation.return_value = {
            "backend": "ollama",
            "values": {"temperature": 0.3},
            "sources": {"temperature": "session"},
            "warnings": [],
            "layers": {"profile": {}, "agent": {}, "session": {"temperature": 0.3}},
        }
        app, notes = self._app(agent)
        self.assertTrue(commands.handle_generation(
            app, ["set", "temperature", "0.3"]))
        agent.set_generation.assert_called_once_with({"temperature": 0.3})
        self.assertTrue(commands.handle_generation(
            app, ["unset", "temperature"]))
        agent.clear_generation.assert_called_once_with(["temperature"])
        self.assertTrue(commands.handle_generation(app, ["clear"]))
        agent.clear_generation.assert_called_with()

    def test_set_rejects_invalid_value(self) -> None:
        agent = mock.Mock()
        app, notes = self._app(agent)
        self.assertTrue(commands.handle_generation(
            app, ["set", "temperature", "lava"]))
        agent.set_generation.assert_not_called()
        self.assertTrue(any("Could not set" in note for note in notes))

    def test_extra_set_uses_extra_namespace(self) -> None:
        agent = mock.Mock()
        agent.current_generation.return_value = {
            "backend": "ollama", "values": {}, "sources": {}, "warnings": [],
            "layers": {"profile": {}, "agent": {}, "session": {}},
        }
        app, notes = self._app(agent)
        self.assertTrue(commands.handle_generation(
            app, ["set", "extra.min_p", "0.05"]))
        agent.set_generation.assert_called_once_with(
            {"extra": {"min_p": 0.05}})

    def test_profile_add_parser_accepts_generation_options(self) -> None:
        options, error = commands._parse_profile_add_options(
            None,
            ["myprofile", "provider=ollama", "model=m",
             "generation.temperature=0.5",
             "generation.extra.min_p=0.05",
             "generation.stop=alpha,beta"],
        )
        self.assertIsNone(error)
        self.assertEqual(options["generation"]["temperature"], 0.5)
        self.assertEqual(options["generation"]["extra"], {"min_p": 0.05})
        self.assertEqual(options["generation"]["stop"], ["alpha", "beta"])

    def test_profile_add_parser_rejects_bad_generation_key(self) -> None:
        options, error = commands._parse_profile_add_options(
            None,
            ["myprofile", "provider=ollama", "model=m", "generation.bogus=1"],
        )
        self.assertIsNotNone(error)


class ApiGenerationHookTests(unittest.TestCase):
    def test_request_generation_applies_as_session_layer(self) -> None:
        from pyagent.api import _apply_request_generation, HTTPException

        agent = mock.Mock()
        request = SimpleNamespace(generation={"temperature": 0.25})
        self.assertIs(_apply_request_generation(agent, request), agent)
        agent.set_generation.assert_called_once_with({"temperature": 0.25})

    def test_request_generation_invalid_returns_400(self) -> None:
        from pyagent.api import _apply_request_generation, HTTPException

        agent = mock.Mock()
        agent.set_generation.side_effect = ValueError("bad generation")
        agent.close = mock.Mock()
        request = SimpleNamespace(generation={"temperature": 99})
        with self.assertRaises(HTTPException) as ctx:
            _apply_request_generation(agent, request)
        self.assertEqual(ctx.exception.status_code, 400)

    def test_request_without_generation_is_noop(self) -> None:
        from pyagent.api import _apply_request_generation

        agent = mock.Mock()
        request = SimpleNamespace(generation=None)
        self.assertIs(_apply_request_generation(agent, request), agent)
        agent.set_generation.assert_not_called()


class CliGenerationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.user_dir = os.path.join(self.tmp.name, "user")
        os.makedirs(self.user_dir)
        self.profiles_path = os.path.join(self.tmp.name, "profiles.json")

    def _run_cli(self, argv):
        import contextlib
        import io
        from pyagent.main import main

        stdout = io.StringIO()
        stderr = io.StringIO()
        with mock.patch.dict(os.environ, {
            "PYAGENT_USER_DIR": self.user_dir,
            "PYAGENT_MODEL_PROFILES_PATH": self.profiles_path,
        }):
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                try:
                    main(argv)
                    code = 0
                except SystemExit as exc:
                    code = exc.code if isinstance(exc.code, int) else 1
        return code, stdout.getvalue()

    def _profiles(self):
        code, out = self._run_cli(["profiles", "list", "--json"])
        self.assertEqual(code, 0, out)
        return json.loads(out)["data"]

    def test_profiles_create_and_show_with_generation(self) -> None:
        code, out = self._run_cli([
            "profiles", "create", "--name", "gen", "--provider", "ollama",
            "--model", "m", "--generation", '{"temperature": 0.2, "extra": {"min_p": 0.05}}',
            "--json",
        ])
        self.assertEqual(code, 0, out)
        data = json.loads(out)["data"]
        self.assertEqual(data["generation"]["temperature"], 0.2)
        code, out = self._run_cli(["profiles", "show", "gen", "--json"])
        self.assertEqual(code, 0, out)
        shown = json.loads(out)["data"]
        self.assertEqual(shown["generation"], {
                         "temperature": 0.2, "extra": {"min_p": 0.05}})

    def test_profiles_update_merges_and_deletes_keys(self) -> None:
        code, out = self._run_cli([
            "profiles", "create", "--name", "gen2", "--provider", "ollama",
            "--model", "m", "--generation", '{"temperature": 0.7, "seed": 42}', "--json",
        ])
        self.assertEqual(code, 0, out)
        code, out = self._run_cli([
            "profiles", "update", "gen2", "--generation", '{"seed": null, "top_p": 0.5}',
            "--json",
        ])
        self.assertEqual(code, 0, out)
        data = json.loads(out)["data"]
        self.assertEqual(data["generation"], {
                         "temperature": 0.7, "top_p": 0.5})
        code, out = self._run_cli([
            "profiles", "update", "gen2", "--clear-generation", "--json",
        ])
        self.assertEqual(code, 0, out)
        self.assertEqual(json.loads(out)["data"]["generation"], {})

    def test_profiles_create_rejects_invalid_generation(self) -> None:
        code, out = self._run_cli([
            "profiles", "create", "--name", "bad", "--provider", "ollama",
            "--model", "m", "--generation", '{"temperature": 99}', "--json",
        ])
        self.assertNotEqual(code, 0)

    def test_agents_create_and_update_generation(self) -> None:
        code, out = self._run_cli([
            "agents", "create", "gen-agent", "--generation", '{"temperature": 0.15}',
            "--json",
        ])
        self.assertEqual(code, 0, out)
        self.assertEqual(json.loads(out)["data"]["generation"], {
                         "temperature": 0.15})
        code, out = self._run_cli([
            "agents", "update", "gen-agent", "--clear-generation", "--json",
        ])
        self.assertEqual(code, 0, out)
        self.assertIsNone(json.loads(out)["data"]["generation"])


class FormatTests(unittest.TestCase):
    def test_format_empty_and_values(self) -> None:
        self.assertIn("unlimited", format_generation({}))
        text = format_generation(
            {"temperature": 0.2, "max_tokens": -1, "extra": {"min_p": 0.05}})
        self.assertIn("max_tokens=unlimited", text)
        self.assertIn("temperature=0.2", text)
        self.assertIn("min_p", text)

    def test_max_tokens_renders_numeric(self) -> None:
        self.assertIn("max_tokens=512", format_generation({"max_tokens": 512}))


if __name__ == "__main__":
    unittest.main()
