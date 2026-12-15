"""Shared helpers for PyAgent's compatibility, security, and reliability tests.

This module is test-only. It deliberately avoids importing test case classes so
unittest discovery does not accidentally run another module's tests twice.
"""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from typing import Any, Iterable
from uuid import uuid4


FIXTURES = Path(__file__).resolve().parent / "test_fixtures"


def fixture_path(*parts: str) -> Path:
    return FIXTURES.joinpath(*parts)


def load_fixture_json(*parts: str) -> Any:
    return json.loads(fixture_path(*parts).read_text(encoding="utf-8"))


def load_fixture_jsonl(*parts: str) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in fixture_path(*parts).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def route_contract(app: Any) -> list[dict[str, Any]]:
    """Return a deterministic HTTP route surface for compatibility checks."""
    routes = []
    for route in app.routes:
        methods = getattr(route, "methods", None)
        if methods:
            routes.append({
                "methods": sorted(methods),
                "path": route.path,
            })
    return sorted(routes, key=lambda item: item["path"])


def decode_sse_frames(frames: Iterable[str]) -> tuple[list[dict[str, Any]], list[str]]:
    """Decode SSE frames into JSON events and comment payloads."""
    events: list[dict[str, Any]] = []
    comments: list[str] = []
    text = "".join(frames)
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        if block.startswith(":"):
            comments.append(block[1:].strip())
            continue
        data_lines = []
        for line in block.splitlines():
            if line.startswith("data:"):
                data_lines.append(line.partition(":")[2].lstrip())
        if data_lines:
            events.append(json.loads("\n".join(data_lines)))
    return events, comments


def wait_until(predicate, *, timeout: float = 3.0, interval: float = 0.01) -> bool:
    """Wait for a thread-owned condition without an unbounded sleep."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


class FakeStreamAgent:
    """Small synchronous agent double used by streaming contract tests."""

    def __init__(
        self,
        events: Iterable[Any],
        *,
        run_id: str | None = None,
        delay: float = 0.0,
        close_callback=None,
    ) -> None:
        self.events = list(events)
        self.run_id = run_id or str(uuid4())
        self.delay = delay
        self.close_callback = close_callback
        self.closed = threading.Event()
        self.generator_closed = threading.Event()
        self.close_reasons: list[str] = []
        self.prepare_sources: list[str] = []

    def prepare_run(self, *, source: str) -> str:
        self.prepare_sources.append(source)
        return self.run_id

    def run(self, _message: str):
        try:
            for event in self.events:
                if self.delay:
                    time.sleep(self.delay)
                if isinstance(event, BaseException):
                    raise event
                yield event
        finally:
            self.generator_closed.set()

    def close(self, *, reason: str = "test") -> None:
        self.close_reasons.append(reason)
        self.closed.set()
        if self.close_callback is not None:
            self.close_callback()
