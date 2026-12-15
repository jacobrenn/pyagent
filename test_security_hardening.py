"""Security-boundary regression tests for PyAgent's documented trust model.

These tests use synthetic credentials and temporary files only. They exercise
allow/deny behavior without invoking real models, shells, or remote services.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest import mock
from uuid import uuid4
import zipfile

from fastapi.testclient import TestClient

from pyagent.api import create_app
from test_support import fixture_path, load_fixture_jsonl


class HttpAuthBoundaryTests(unittest.TestCase):
    def setUp(self):
        self.env = mock.patch.dict(
            os.environ,
            {"PYAGENT_SERVER_API_KEY": "route-secret-canary"},
            clear=False,
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        self.client = TestClient(create_app())
        self.addCleanup(self.client.close)

    @staticmethod
    def _sample_path(path):
        return (
            path
            .replace("{name:path}", "sample")
            .replace("{name}", "sample")
            .replace("{run_id}", "12345678-1234-5678-1234-567812345678")
        )

    def test_every_non_public_route_requires_authentication(self):
        public_route_paths = {
            "/",
            "/ui",
            "/ui/",
            "/ui/{path:path}",
            "/health",
            "/docs",
            "/docs/oauth2-redirect",
            "/redoc",
            "/openapi.json",
        }
        checked = []
        for route in create_app().routes:
            methods = getattr(route, "methods", None)
            if not methods or route.path in public_route_paths:
                continue
            path = self._sample_path(route.path)
            for method in sorted(methods):
                with self.subTest(method=method, path=route.path):
                    response = self.client.request(method, path)
                    self.assertEqual(response.status_code, 401)
                    self.assertEqual(
                        response.json(),
                        {"detail": "Missing or invalid API key."},
                    )
                    self.assertTrue(
                        response.headers["WWW-Authenticate"].startswith("Bearer")
                    )
                    checked.append((method, route.path))
        self.assertGreater(len(checked), 50)

    def test_public_path_classification_is_explicit(self):
        from pyagent.api import _is_public_server_path

        public = (
            "/",
            "/health",
            "/health/",
            "/docs",
            "/docs/",
            "/docs/oauth2-redirect",
            "/redoc",
            "/openapi.json",
            "/ui",
            "/ui/",
            "/ui/client/route",
            "/ui/assets/app.js",
        )
        protected = (
            "/version",
            "/profiles",
            "/sessions",
            "/sessions/capabilities",
            "/run",
            "/run/stream",
            "/agents",
            "/mcp",
            "/tools",
            "/skills",
            "/prompts",
            "/extensions",
        )
        for path in public:
            with self.subTest(path=path):
                self.assertTrue(_is_public_server_path(path))
        for path in protected:
            with self.subTest(path=path):
                self.assertFalse(_is_public_server_path(path))

    def test_bearer_parser_rejects_malformed_and_mismatched_values(self):
        from pyagent.api import _has_valid_server_api_key

        valid = {
            "Bearer secret": True,
            "bearer secret": True,
            "BEARER secret": True,
            "Bearer wrong": False,
            "Basic secret": False,
            "Bearer": False,
            "Bearer ": False,
            "Bearer secret extra": False,
            "": False,
            None: False,
        }
        for header, expected in valid.items():
            with self.subTest(header=header):
                self.assertIs(
                    _has_valid_server_api_key(header, "secret"), expected)

    def test_unknown_paths_are_denied_before_authentication(self):
        self.assertEqual(
            self.client.get("/not-a-real-route").status_code, 401)
        response = self.client.get(
            "/not-a-real-route",
            headers={"Authorization": "Bearer route-secret-canary"},
        )
        self.assertEqual(response.status_code, 404)

    def test_validation_errors_do_not_echo_request_input(self):
        canary = "validation-input-canary"
        response = self.client.post(
            "/run",
            json={
                "message": 123,
                "generation": {"temperature": canary},
            },
            headers={"Authorization": "Bearer route-secret-canary"},
        )
        self.assertEqual(response.status_code, 422)
        self.assertNotIn(canary, response.text)
        for error in response.json()["detail"]:
            self.assertNotIn("input", error)
            self.assertNotIn("ctx", error)


class ArchiveAndResourceSecurityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.user_dir = self.root / "user"
        self.user_dir.mkdir()

    def _zip(self, entries):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            for name, content, kind in entries:
                if kind == "symlink":
                    info = zipfile.ZipInfo(name)
                    info.external_attr = (stat.S_IFLNK | 0o777) << 16
                    archive.writestr(info, content)
                else:
                    archive.writestr(name, content)
        return buffer.getvalue()

    def test_extension_zip_rejects_symlink_entries(self):
        from pyagent.extension_resources import install_extension_bytes

        payload = self._zip([
            ("safe/__init__.py", "", "file"),
            ("safe/link.py", "../../outside.py", "symlink"),
        ])
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            install_extension_bytes(
                payload,
                source_name="safe.zip",
                user_dir=self.user_dir,
            )
        self.assertFalse((self.user_dir / "extensions" / "safe").exists())
        self.assertFalse((self.root / "outside.py").exists())

    def test_extension_zip_rejects_backslash_traversal(self):
        from pyagent.extension_resources import install_extension_bytes

        payload = self._zip([
            ("safe/__init__.py", "", "file"),
            ("safe\\..\\escaped.py", "bad", "file"),
        ])
        with self.assertRaisesRegex(ValueError, "Unsafe path"):
            install_extension_bytes(
                payload,
                source_name="safe.zip",
                user_dir=self.user_dir,
            )
        self.assertFalse((self.root / "escaped.py").exists())

    def test_extension_zip_enforces_file_count_and_requires_package(self):
        from pyagent.extension_resources import install_extension_bytes

        two_files = self._zip([
            ("safe/__init__.py", "", "file"),
            ("safe/extra.py", "", "file"),
        ])
        with mock.patch(
            "pyagent.extension_resources.MAX_EXTENSION_ARCHIVE_FILES", 1
        ):
            with self.assertRaisesRegex(ValueError, "more than"):
                install_extension_bytes(
                    two_files,
                    source_name="safe.zip",
                    user_dir=self.user_dir,
                )

        no_init = self._zip([("safe/readme.txt", "hello", "file")])
        with self.assertRaisesRegex(ValueError, "__init__.py"):
            install_extension_bytes(
                no_init,
                source_name="safe.zip",
                user_dir=self.user_dir,
            )

        extensions = self.user_dir / "extensions"
        if extensions.exists():
            leftovers = [
                path.name for path in extensions.iterdir()
                if path.name.startswith(".safe.")
            ]
            self.assertEqual(leftovers, [])
        self.assertFalse((extensions / "safe").exists())

    def test_resource_names_are_reduced_to_safe_basenames(self):
        from pyagent.resources import PROMPT_KIND, install_resource_bytes

        result = install_resource_bytes(
            PROMPT_KIND,
            b"safe prompt",
            source_name="../../source.txt",
            name="../escape.txt",
            user_dir=self.user_dir,
        )
        expected = self.user_dir / "system_prompts" / "escape.txt"
        self.assertEqual(result.destination, expected.resolve())
        self.assertEqual(expected.read_bytes(), b"safe prompt")
        self.assertFalse((self.root / "escape.txt").exists())

        with self.assertRaises(ValueError):
            install_resource_bytes(
                PROMPT_KIND,
                b"bad",
                source_name="prompt.txt",
                name="..",
                user_dir=self.user_dir,
            )


class SensitiveFileAndLogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    @unittest.skipIf(os.name == "nt", "POSIX mode bits are not stable on Windows")
    def test_run_logs_are_created_owner_only(self):
        from pyagent.session_logger import SessionLogger

        logger = SessionLogger(self.root / "logs", run_id=str(uuid4()))
        self.addCleanup(logger.close)
        logger.info("sensitive")
        logger.close()
        self.assertEqual(stat.S_IMODE(logger.path.stat().st_mode), 0o600)

    def test_session_reader_rejects_nonstandard_json_constants(self):
        from pyagent.session_store import SessionError, SessionStore

        user_dir = self.root / "user"
        logs = user_dir / "logs"
        logs.mkdir(parents=True)
        run_id = "12345678-1234-5678-1234-567812345678"
        target = logs / f"run-2026-01-01T00-00-00Z-{run_id}.jsonl"
        records = load_fixture_jsonl("run-logs", "v1_completed.jsonl")
        records[0]["nonstandard"] = float("nan")
        target.write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(SessionError, "Invalid JSON constant"):
            SessionStore(user_dir).inspect(run_id)

    def test_session_reader_rejects_records_after_terminal_checkpoint(self):
        from pyagent.session_store import SessionError, SessionStore

        user_dir = self.root / "user"
        logs = user_dir / "logs"
        logs.mkdir(parents=True)
        run_id = "12345678-1234-5678-1234-567812345678"
        target = logs / f"run-2026-01-01T00-00-00Z-{run_id}.jsonl"
        records = load_fixture_jsonl("run-logs", "v1_completed.jsonl")
        records.append({
            "schema_version": 1,
            "run_id": run_id,
            "sequence": 4,
            "timestamp": "2026-01-01T00:00:03+00:00",
            "type": "message",
            "attributes": {
                "message": {"role": "assistant", "content": "after end"}
            },
        })
        target.write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(SessionError, "after run_end"):
            SessionStore(user_dir).inspect(run_id)

    def test_session_reader_enforces_message_content_limit(self):
        from pyagent.session_store import SessionError, SessionStore

        user_dir = self.root / "user"
        logs = user_dir / "logs"
        logs.mkdir(parents=True)
        run_id = "12345678-1234-5678-1234-567812345678"
        target = logs / f"run-2026-01-01T00-00-00Z-{run_id}.jsonl"
        target.write_bytes(
            fixture_path("run-logs", "v1_completed.jsonl").read_bytes())
        with mock.patch("pyagent.session_store.MAX_CONTENT_CHARS", 1):
            with self.assertRaisesRegex(SessionError, "content is invalid"):
                SessionStore(user_dir).load(run_id)

    def test_session_discovery_enforces_file_count_limit(self):
        from pyagent.session_store import SessionError, SessionStore

        user_dir = self.root / "user"
        logs = user_dir / "logs"
        logs.mkdir(parents=True)
        for index in range(2):
            run_id = f"12345678-1234-5678-1234-56781234567{index}"
            (logs / f"run-2026-01-01T00-00-0{index}Z-{run_id}.jsonl").write_text(
                "{}\n", encoding="utf-8")
        with mock.patch("pyagent.session_store.MAX_LOG_FILES", 1):
            with self.assertRaisesRegex(SessionError, "Too many run files"):
                SessionStore(user_dir).list()


if __name__ == "__main__":
    unittest.main()
