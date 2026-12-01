"""Tests for the Agent Skills implementation (pyagent.skills)."""

from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from unittest import mock

from pyagent.compaction import CompactionLimits, manage_context
from pyagent.project_context import load_full_context
from pyagent.resources import (
    SKILL_KIND,
    install_skill_source,
    remove_resource,
)
from pyagent.skills import (
    SKILL_FILENAME,
    SkillSession,
    build_skill_catalog,
    discover_skills,
    is_skill_content_message,
    list_available_skills,
    parse_skill_document,
    resolve_available_skill,
)
from pyagent.tools import create_default_tool_registry
from pyagent.config import AppConfig

FRONTMATTER = "---\nname: {name}\ndescription: {description}\n---\n\n{body}"


def write_skill(root: Path, name: str, *, description: str = "", body: str = "Do the thing.\n",
                dir_name: str | None = None, extra: str = "") -> Path:
    skill_dir = root / (dir_name or name)
    skill_dir.mkdir(parents=True, exist_ok=True)
    desc = description or f"{name} skill for tests."
    content = FRONTMATTER.format(name=name, description=desc, body=body)
    if extra:
        content = f"---\nname: {name}\ndescription: {desc}\n{extra}---\n\n{body}"
    skill_md = skill_dir / SKILL_FILENAME
    skill_md.write_text(content, encoding="utf-8")
    return skill_md


class SkillTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = __import__("tempfile").TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.user_dir = self.base / "user"
        self.project = self.base / "project"
        self.agents_dir = self.base / "agents"
        self.project.mkdir(parents=True)
        patcher = mock.patch.dict(
            os.environ, {"PYAGENT_AGENTS_DIR": str(self.agents_dir)}
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def user_skill(self, name, **kwargs):
        root = self.user_dir / "skills"
        root.mkdir(parents=True, exist_ok=True)
        return write_skill(root, name, **kwargs)

    def project_skill(self, name, **kwargs):
        root = self.project / "skills"
        root.mkdir(parents=True, exist_ok=True)
        return write_skill(root, name, **kwargs)


class ParsingTests(unittest.TestCase):
    def test_parse_minimal_skill(self):
        fields, body = parse_skill_document(
            "---\nname: pdf-processing\ndescription: Extract PDF text.\n---\n\nDo it.\n")
        self.assertEqual(fields["name"], "pdf-processing")
        self.assertEqual(fields["description"], "Extract PDF text.")
        self.assertEqual(body, "Do it.")

    def test_missing_description_rejected(self):
        with self.assertRaises(Exception):
            parse_skill_document("---\nname: x\n---\n\nbody\n")

    def test_unquoted_colon_description_is_rescued(self):
        fields, _ = parse_skill_document(
            "---\nname: x\ndescription: Use when: the user asks about PDFs\n---\n\nbody\n")
        self.assertEqual(fields["description"],
                         "Use when: the user asks about PDFs")

    def test_unparseable_yaml_rejected(self):
        with self.assertRaises(Exception):
            parse_skill_document("---\n: : :\n  ::\n---\n\nbody\n")

    def test_non_mapping_frontmatter_rejected(self):
        with self.assertRaises(Exception):
            parse_skill_document("---\n- just\n- a\n- list\n---\n\nbody\n")


class DiscoveryTests(SkillTestCase):
    def test_discovers_user_and_project_skills(self):
        self.user_skill("alpha")
        self.project_skill("beta")
        skills = discover_skills(self.project, user_dir=self.user_dir).skills
        by_id = {s.id: s for s in skills}
        self.assertIn("user:alpha", by_id)
        self.assertIn("project:beta", by_id)
        self.assertEqual(by_id["project:beta"].trust, "project-auto")
        self.assertEqual(by_id["user:alpha"].trust, "user")

    def test_project_overrides_user_for_bare_names(self):
        self.user_skill("review", description="user version")
        self.project_skill("review", description="project version")
        bare = resolve_available_skill(
            "review", self.project, user_dir=self.user_dir)
        self.assertEqual(bare.scope, "project")
        self.assertEqual(bare.description, "project version")
        self.assertEqual(
            resolve_available_skill(
                "user:review", self.project, user_dir=self.user_dir).description,
            "user version",
        )
        self.assertEqual(
            resolve_available_skill(
                "project:review", self.project, user_dir=self.user_dir).description,
            "project version",
        )

    def test_pyagent_dir_wins_over_agents_dir_within_scope(self):
        agents_root = self.project / ".agents" / "skills"
        pyagent_root = self.project / ".pyagent" / "skills"
        write_skill(agents_root, "review", description="agents dir version")
        write_skill(pyagent_root, "review", description="pyagent dir version")
        skills = discover_skills(self.project, user_dir=self.user_dir).skills
        match = [s for s in skills if s.scope ==
                 "project" and s.name == "review"]
        self.assertEqual(len(match), 1)
        self.assertEqual(match[0].description, "pyagent dir version")

    def test_agents_dir_is_discovered(self):
        write_skill(self.project / ".agents" / "skills", "shared")
        write_skill(self.agents_dir, "crossclient")
        names = {s.name for s in discover_skills(
            self.project, user_dir=self.user_dir).skills}
        self.assertIn("shared", names)
        self.assertIn("crossclient", names)

    def test_invalid_skill_is_skipped_and_reported(self):
        root = self.user_dir / "skills"
        root.mkdir(parents=True)
        bad = root / "broken"
        bad.mkdir()
        (bad / SKILL_FILENAME).write_text(
            "---\nname: broken\n---\n\nno description\n", encoding="utf-8")
        discovery = discover_skills(self.project, user_dir=self.user_dir)
        self.assertEqual(
            [s for s in discovery.skills if s.scope == "user"], [])
        self.assertTrue(any("description" in d for d in discovery.diagnostics))
        with_invalid = discover_skills(
            self.project, user_dir=self.user_dir, include_invalid=True).skills
        self.assertEqual(len(with_invalid), 1)
        self.assertTrue(with_invalid[0].error)

    def test_legacy_flat_files_are_reported_not_loaded(self):
        root = self.user_dir / "skills"
        root.mkdir(parents=True)
        (root / "old.md").write_text("# legacy", encoding="utf-8")
        discovery = discover_skills(self.project, user_dir=self.user_dir)
        self.assertEqual(discovery.skills, ())
        self.assertTrue(
            any("no longer supported" in d for d in discovery.diagnostics))

    def test_name_mismatch_warns_but_loads(self):
        write_skill(self.user_dir / "skills",
                    "actual-name", dir_name="dir-name")
        skills = list_available_skills(self.project, user_dir=self.user_dir)
        self.assertEqual(len(skills), 1)
        self.assertTrue(any("does not match directory" in d
                            for d in skills[0].diagnostics))

    def test_resolve_rejects_traversal_and_paths(self):
        self.user_skill("review")
        self.assertIsNone(resolve_available_skill("../review", self.project,
                                                  user_dir=self.user_dir))
        self.assertIsNone(resolve_available_skill("a/b", self.project,
                                                  user_dir=self.user_dir))


class CatalogTests(SkillTestCase):
    def test_catalog_empty_without_skills(self):
        self.assertEqual(
            build_skill_catalog(list_available_skills(
                self.project, user_dir=self.user_dir)),
            "",
        )

    def test_catalog_lists_skills_with_location(self):
        self.project_skill("review", description="Review <code> strictly")
        catalog = build_skill_catalog(
            list_available_skills(self.project, user_dir=self.user_dir))
        self.assertIn("<available_skills>", catalog)
        self.assertIn("<name>review</name>", catalog)
        self.assertIn("&lt;code&gt;", catalog)  # XML-escaped
        self.assertIn("<location>", catalog)
        self.assertIn("activate_skill", catalog)

    def test_catalog_excludes_eager_loaded_skills(self):
        skill_md = self.project_skill("review")
        skills = list_available_skills(self.project, user_dir=self.user_dir)
        catalog = build_skill_catalog(skills, exclude_paths={skill_md})
        self.assertEqual(catalog, "")

    def test_catalog_prefers_project_over_user_for_same_name(self):
        self.user_skill("review", description="user version")
        self.project_skill("review", description="project version")
        catalog = build_skill_catalog(
            list_available_skills(self.project, user_dir=self.user_dir))
        self.assertEqual(catalog.count("<name>review</name>"), 1)
        self.assertIn("project version", catalog)

    def test_load_full_context_includes_catalog_and_excludes_eager(self):
        self.project_skill("review", description="Review checklist",
                           body="EAGER BODY MARKER")
        text, _sources = load_full_context(
            self.project, user_dir=self.user_dir)
        self.assertIn("<available_skills>", text)
        self.assertNotIn("EAGER BODY MARKER", text)
        eager, _ = load_full_context(
            self.project, user_dir=self.user_dir,
            loaded_user_skills=["project:review"])
        self.assertIn("EAGER BODY MARKER", eager)
        self.assertNotIn("<available_skills>", eager)


class ActivationTests(SkillTestCase):
    def test_activate_returns_wrapped_content_and_resources(self):
        skill_md = self.project_skill("review", body="Checklist step 1.")
        (skill_md.parent / "scripts").mkdir()
        (skill_md.parent / "scripts" / "helper.py").write_text("print('hi')")
        session = SkillSession(self.project, self.user_dir)
        output = session.activate("review")
        self.assertTrue(output.startswith('<skill_content name="review">'))
        self.assertIn("Checklist step 1.", output)
        self.assertIn("scripts/helper.py", output)
        self.assertIn("Skill directory:", output)
        self.assertNotIn("SKILL.md\n-", output)  # SKILL.md itself not listed

    def test_activate_is_not_repeated(self):
        self.project_skill("review")
        session = SkillSession(self.project, self.user_dir)
        first = session.activate("review")
        second = session.activate("review")
        self.assertNotIn("already active", first)
        self.assertIn("already active", second)

    def test_activate_unknown_skill_lists_available(self):
        self.project_skill("review")
        session = SkillSession(self.project, self.user_dir)
        output = session.activate("nope")
        self.assertIn("Error", output)
        self.assertIn("review", output)

    def test_activate_without_any_skills(self):
        session = SkillSession(self.project, self.user_dir)
        self.assertIn("No skills are available", session.activate("nope"))

    def test_on_activate_callback_fires_once(self):
        self.project_skill("review")
        calls = []
        session = SkillSession(self.project, self.user_dir,
                               on_activate=calls.append)
        session.activate("review")
        session.activate("review")
        self.assertEqual(calls, ["project:review"])

    def test_scoped_activation(self):
        self.user_skill("review", body="USER BODY MARKER")
        self.project_skill("review", body="PROJECT BODY MARKER")
        session = SkillSession(self.project, self.user_dir)
        out_user = session.activate("user:review")
        out_project = session.activate("project:review")
        self.assertIn("USER BODY MARKER", out_user)
        self.assertIn("PROJECT BODY MARKER", out_project)

    def test_tool_registered_only_with_session(self):
        config = AppConfig(user_dir=str(self.user_dir))
        plain = create_default_tool_registry(config)
        self.assertFalse(plain.has("activate_skill"))
        registry = create_default_tool_registry(
            config, skill_session=SkillSession(self.project, self.user_dir))
        self.assertTrue(registry.has("activate_skill"))
        result = registry.execute("activate_skill", {"name": "anything"})
        self.assertIn("Error", result)


class CompactionTests(SkillTestCase):
    def test_skill_output_survives_pruning(self):
        self.project_skill("review", body="REVIEW INSTRUCTIONS " + "x" * 2000)
        skill_msg = {
            "role": "tool",
            "name": "activate_skill",
            "content": "<skill_content name=\"review\">\nREVIEW INSTRUCTIONS\n</skill_content>",
        }
        big_other = {"role": "tool", "name": "read_file",
                     "content": "y" * 5000}
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
            skill_msg,
            big_other,
        ] + [{"role": "user", "content": f"filler {i} " + "z" * 2000}
             for i in range(6)]
        limits = CompactionLimits(enabled=True, soft_tokens=1, hard_tokens=10**9,
                                  keep_recent_tokens=10, max_summary_tokens=100,
                                  model=None)
        compacted, _report = manage_context(messages, limits=limits)
        skill_msgs = [m for m in compacted
                      if is_skill_content_message(m)]
        self.assertEqual(len(skill_msgs), 1)
        self.assertIn("REVIEW INSTRUCTIONS", skill_msgs[0]["content"])

    def test_legacy_skill_marker_detected(self):
        self.assertTrue(is_skill_content_message(
            {"role": "tool", "name": "x", "content": "<skill_content name=\"a\">body"}))
        self.assertFalse(is_skill_content_message(
            {"role": "tool", "name": "read_file", "content": "hello"}))


class InstallTests(SkillTestCase):
    def test_install_from_directory(self):
        src = self.base / "src-skill"
        write_skill(src.parent, "src-skill", body="Installed body")
        (src / "references").mkdir()
        (src / "references" / "ref.md").write_text("reference", encoding="utf-8")
        result = install_skill_source(str(src), user_dir=self.user_dir)
        self.assertEqual(result.destination.name, "src-skill")
        self.assertTrue((result.destination / SKILL_FILENAME).is_file())
        self.assertEqual(
            (result.destination / "references" / "ref.md").read_text(), "reference")

    def test_install_rejects_missing_skill_md(self):
        src = self.base / "not-a-skill"
        src.mkdir()
        (src / "README.md").write_text("# hi", encoding="utf-8")
        with self.assertRaises(ValueError):
            install_skill_source(str(src), user_dir=self.user_dir)

    def test_install_rejects_invalid_frontmatter(self):
        src = self.base / "bad-skill"
        src.mkdir()
        (src / SKILL_FILENAME).write_text("no frontmatter here", encoding="utf-8")
        with self.assertRaises(ValueError):
            install_skill_source(str(src), user_dir=self.user_dir)

    def test_install_refuses_overwrite_without_force(self):
        src = self.base / "src-skill"
        write_skill(self.base, "src-skill")
        install_skill_source(str(src), user_dir=self.user_dir)
        with self.assertRaises(ValueError):
            install_skill_source(str(src), user_dir=self.user_dir)
        install_skill_source(str(src), user_dir=self.user_dir, force=True)

    def test_install_single_skill_file(self):
        src = self.base / "standalone.md"
        src.write_text(
            "---\nname: standalone\ndescription: Standalone skill.\n---\n\nBody.\n",
            encoding="utf-8")
        result = install_skill_source(str(src), user_dir=self.user_dir)
        self.assertEqual(result.destination.resolve(),
                         (Path(self.user_dir) / "skills" / "standalone").resolve())
        self.assertEqual(
            (result.destination / SKILL_FILENAME).read_text(encoding="utf-8"),
            src.read_text(encoding="utf-8"))

    def test_install_flat_markdown_without_frontmatter_rejected(self):
        src = self.base / "legacy.md"
        src.write_text("# just markdown\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            install_skill_source(str(src), user_dir=self.user_dir)

    def test_remove_installed_skill_removes_directory(self):
        src = self.base / "src-skill"
        write_skill(self.base, "src-skill")
        result = install_skill_source(str(src), user_dir=self.user_dir)
        removed = remove_resource(
            SKILL_KIND, "src-skill", user_dir=self.user_dir)
        self.assertFalse(result.destination.exists())
        self.assertEqual(removed, result.destination)


if __name__ == "__main__":
    unittest.main()


class AgentIntegrationTests(SkillTestCase):
    """End-to-end: catalog in the prompt, model calls activate_skill."""

    def test_model_activates_skill_via_tool(self):
        from pyagent.agent import Agent
        from pyagent.project_context import load_full_context

        self.project_skill("review", description="Review checklist skill.",
                           body="STEP ONE: check the tests.")
        context, _sources = load_full_context(
            self.project, user_dir=self.user_dir)
        self.assertIn("<available_skills>", context)

        config = AppConfig(
            user_dir=str(self.user_dir),
            mcp_enabled=False,
            user_tools_enabled=False,
            max_iterations=3,
        )
        agent = Agent(config=config, project_context=context,
                      workspace=self.project)

        class FakeClient:
            def __init__(self):
                self.profile = type("P", (), {"model": "dummy-model"})()
                self.calls = 0
                self.seen = []

            def chat_stream(self, messages, tools=None):
                self.seen.append((messages, tools))
                self.calls += 1
                if self.calls == 1:
                    yield {"tool_calls": [{
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "activate_skill",
                                     "arguments": json.dumps({"name": "review"})},
                    }]}
                else:
                    yield {"content": "done"}

        agent.client = FakeClient()
        events = list(agent.run("review this"))
        tool_results = [
            e for e in events
            if e.get("type") == "tool_result" and e.get("name") == "activate_skill"
        ]
        self.assertEqual(len(tool_results), 1)
        self.assertIn("STEP ONE: check the tests.", tool_results[0]["result"])
        self.assertIn("<skill_content", tool_results[0]["result"])
        # The model saw the catalog in the system prompt on the first call.
        self.assertIn("<available_skills>",
                      agent.client.seen[0][0][0]["content"])
        # The tool result carrying the skill body is in history...
        tool_messages = [m for m in agent.messages if m.get("role") == "tool"]
        self.assertTrue(any("<skill_content" in str(m.get("content"))
                        for m in tool_messages))
        # ...and the activation was recorded for run metadata.
        self.assertIn("project:review", agent.run_metadata.get(
            "skills_activated", []))


class CatalogBudgetTests(SkillTestCase):
    def test_catalog_respects_budget(self):
        for i in range(80):
            self.user_skill(f"skill-{i:03d}", description="x " * 400)
        catalog = build_skill_catalog(
            list_available_skills(self.project, user_dir=self.user_dir))
        self.assertLessEqual(len(catalog), 12_500)
        self.assertIn("omitted", catalog)

    def test_catalog_escapes_xml_in_names_and_paths(self):
        # A name with XML-special chars cannot occur (validated), but the
        # description/location path can contain them.
        self.user_skill("ampersand", description="Fish & Chips <deluxe>")
        catalog = build_skill_catalog(
            list_available_skills(self.project, user_dir=self.user_dir))
        self.assertNotIn("Fish & Chips", catalog)
        self.assertIn("Fish &amp; Chips", catalog)
