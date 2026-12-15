"""Reliability contracts for streaming, cleanup, and context management."""

from __future__ import annotations

import asyncio
from datetime import datetime
import unittest

from pyagent.streaming import (
    STREAM_SCHEMA_VERSION,
    encode_sse_comment,
    encode_sse_event,
    stream_agent_sse,
)
from test_support import FakeStreamAgent, decode_sse_frames, wait_until


class StreamingReliabilityTests(unittest.IsolatedAsyncioTestCase):
    async def collect(self, agent, **kwargs):
        completion = kwargs.pop(
            "completion_data",
            lambda response: {"response": response, "log_saved": True},
        )
        frames = []
        async for frame in stream_agent_sse(
            agent,
            "test prompt",
            start_data={"contract": "test"},
            completion_data=completion,
            **kwargs,
        ):
            frames.append(frame)
        return decode_sse_frames(frames)

    async def test_envelope_order_reserved_fields_and_cleanup_order(self):
        order = []
        agent = FakeStreamAgent(
            [
                {
                    "type": "content_delta",
                    "delta": "Hel",
                    "run_id": "spoofed",
                    "sequence": 999,
                    "schema_version": 99,
                },
                {"type": "thinking_delta", "delta": "considering"},
                {"type": "content_delta", "delta": "lo"},
                {"type": "assistant_done", "content": "Hello"},
            ],
            run_id="12345678-1234-5678-1234-567812345678",
            close_callback=lambda: order.append("agent_closed"),
        )

        def completion(response):
            order.append("completion_data")
            return {"response": response, "log_saved": True}

        events, comments = await self.collect(
            agent, completion_data=completion)

        self.assertEqual(comments, [])
        self.assertEqual(
            [event["type"] for event in events],
            ["start", "content_delta", "thinking_delta", "content_delta", "done"],
        )
        self.assertEqual(
            [event["sequence"] for event in events], [1, 2, 3, 4, 5])
        for event in events:
            self.assertEqual(event["schema_version"], STREAM_SCHEMA_VERSION)
            self.assertEqual(
                event["run_id"],
                "12345678-1234-5678-1234-567812345678",
            )
            self.assertIsNotNone(
                datetime.fromisoformat(event["timestamp"]).tzinfo)
        content = [event for event in events if event["type"] == "content_delta"]
        self.assertEqual([event["delta"] for event in content], ["Hel", "lo"])
        self.assertNotIn("spoofed", {event["run_id"] for event in events})
        self.assertNotIn(999, {event["sequence"] for event in events})
        self.assertNotIn(99, {event["schema_version"] for event in events})
        self.assertEqual(events[0]["contract"], "test")
        self.assertEqual(events[-1]["response"], "Hello")
        self.assertTrue(events[-1]["log_saved"])
        self.assertEqual(events[-1]["thinking"], "considering")
        self.assertEqual(order, ["agent_closed", "completion_data"])
        self.assertTrue(agent.generator_closed.is_set())
        self.assertTrue(agent.closed.is_set())
        self.assertEqual(agent.close_reasons, ["api_request_complete"])
        self.assertEqual(agent.prepare_sources, ["api"])

    async def test_error_is_the_only_terminal_event(self):
        agent = FakeStreamAgent([
            {"type": "content_delta", "delta": "before"},
            {"type": "error", "message": "boom"},
            {"type": "content_delta", "delta": "after"},
            {"type": "assistant_done", "content": "must not appear"},
        ])
        events, _ = await self.collect(agent)
        self.assertEqual(
            [event["type"] for event in events],
            ["start", "content_delta", "error"],
        )
        self.assertEqual(events[-1]["code"], "agent_error")
        self.assertEqual(events[-1]["message"], "boom")
        self.assertNotIn("done", {event["type"] for event in events})
        self.assertTrue(agent.closed.is_set())

    async def test_incomplete_and_invalid_agent_streams_fail_closed(self):
        cases = [
            (
                [{"type": "content_delta", "delta": "partial"}],
                "incomplete_run",
            ),
            ([42], "internal_error"),
            ([{"delta": "missing type"}], "internal_error"),
            ([RuntimeError("provider exploded")], "internal_error"),
        ]
        for raw_events, expected_code in cases:
            with self.subTest(expected_code=expected_code, raw=raw_events):
                events, _ = await self.collect(FakeStreamAgent(raw_events))
                self.assertEqual(events[-1]["type"], "error")
                self.assertEqual(events[-1]["code"], expected_code)
                self.assertNotIn("done", {event["type"] for event in events})

    async def test_debug_events_are_opt_in(self):
        raw = [
            {"type": "debug", "message": "provider detail"},
            {"type": "assistant_done", "content": "done"},
        ]
        without_debug, _ = await self.collect(FakeStreamAgent(raw))
        with_debug, _ = await self.collect(
            FakeStreamAgent(raw), include_debug=True)

        self.assertEqual(
            [event["type"] for event in without_debug], ["start", "done"])
        self.assertEqual(
            [event["type"] for event in with_debug],
            ["start", "debug", "done"],
        )
        self.assertEqual(with_debug[1]["message"], "provider detail")

    async def test_backpressure_preserves_order_and_every_event(self):
        count = 150
        agent = FakeStreamAgent(
            [
                *[{"type": "content_delta", "delta": str(index)}
                  for index in range(count)],
                {"type": "assistant_done", "content": "complete"},
            ],
        )
        events, _ = await self.collect(agent, queue_size=1)
        deltas = [
            event["delta"] for event in events
            if event["type"] == "content_delta"
        ]
        self.assertEqual(deltas, [str(index) for index in range(count)])
        self.assertEqual(events[-1]["type"], "done")
        self.assertEqual(
            [event["sequence"] for event in events],
            list(range(1, count + 3)),
        )

    async def test_heartbeat_comments_are_emitted_during_idle_work(self):
        agent = FakeStreamAgent(
            [{"type": "assistant_done", "content": "done"}],
            delay=0.25,
        )
        events, comments = await self.collect(
            agent, heartbeat_seconds=0.01)
        self.assertTrue(any("heartbeat" in comment for comment in comments))
        self.assertEqual(events[-1]["type"], "done")

    async def test_completion_failure_becomes_terminal_error(self):
        def fail_completion(_response):
            raise RuntimeError("log finalization failed")

        agent = FakeStreamAgent([
            {"type": "assistant_done", "content": "answer"},
        ])
        events, _ = await self.collect(
            agent, completion_data=fail_completion)
        self.assertEqual(events[-1]["type"], "error")
        self.assertEqual(events[-1]["code"], "internal_error")
        self.assertIn("log finalization failed", events[-1]["message"])
        self.assertNotIn("done", {event["type"] for event in events})

    async def test_queue_size_has_a_safe_floor(self):
        agent = FakeStreamAgent([
            {"type": "content_delta", "delta": "one"},
            {"type": "assistant_done", "content": "one"},
        ])
        events, _ = await self.collect(agent, queue_size=0)
        self.assertEqual(events[-1]["type"], "done")

    async def test_disconnect_closes_agent_and_run_generator(self):
        completion_calls = []
        agent = FakeStreamAgent(
            [
                *[{"type": "content_delta", "delta": str(index)}
                  for index in range(1000)],
                {"type": "assistant_done", "content": "unreachable"},
            ],
            delay=0.001,
        )
        stream = stream_agent_sse(
            agent,
            "test",
            start_data={},
            completion_data=lambda response: completion_calls.append(response) or {},
            queue_size=1,
        )
        first = await stream.__anext__()
        self.assertIn("event: start", first)
        second = await stream.__anext__()
        self.assertIn("event: content_delta", second)
        await stream.aclose()

        closed = await asyncio.to_thread(
            wait_until,
            lambda: agent.closed.is_set() and agent.generator_closed.is_set(),
            timeout=3.0,
        )
        self.assertTrue(closed)
        self.assertEqual(agent.close_reasons, ["api_request_complete"])
        self.assertEqual(completion_calls, [])

    def test_sse_framing_sanitizes_control_characters(self):
        frame = encode_sse_event({
            "type": "bad\r\nevent: injected",
            "sequence": 7,
            "delta": "line one\nline two",
        })
        lines = frame.splitlines()
        self.assertEqual(lines[0], "id: 7")
        self.assertEqual(lines[1], "event: badevent: injected")
        self.assertFalse(any(line == "event: injected" for line in lines))
        self.assertEqual(len(lines), 4)

        comment = encode_sse_comment("first\r\nsecond\nthird")
        self.assertEqual(comment, ": first  second third\n\n")


class CompactionReliabilityTests(unittest.TestCase):
    def test_tool_blocks_remain_paired_across_compaction_paths(self):
        from pyagent.compaction import manage_context
        from test_compaction import conversation, make_limits

        configurations = [
            {"soft_tokens": 10, "hard_tokens": 100_000,
             "keep_recent_tokens": 120},
            {"soft_tokens": 10, "hard_tokens": 80,
             "keep_recent_tokens": 60},
            {"soft_tokens": 10, "hard_tokens": 1,
             "keep_recent_tokens": 1},
            {"soft_tokens": 10**9, "hard_tokens": 10**9,
             "keep_recent_tokens": 0},
        ]
        for config in configurations:
            with self.subTest(config=config):
                messages = conversation(rounds=6, tool_chars=500)
                compacted, _ = manage_context(
                    messages,
                    limits=make_limits(**config),
                    complete=lambda _system, _user: "SUMMARY",
                )
                index = 0
                while index < len(compacted):
                    message = compacted[index]
                    self.assertNotEqual(message.get("role"), "tool")
                    calls = message.get("tool_calls") or []
                    if not calls:
                        index += 1
                        continue
                    call_ids = [call["id"] for call in calls]
                    outputs = []
                    end = index + 1
                    while (
                        end < len(compacted)
                        and compacted[end].get("role") == "tool"
                    ):
                        outputs.append(compacted[end])
                        end += 1
                    self.assertEqual(
                        [output.get("tool_call_id") for output in outputs],
                        call_ids,
                    )
                    index = end

    def test_compaction_does_not_mutate_input_history(self):
        from copy import deepcopy

        from pyagent.compaction import manage_context
        from test_compaction import conversation, make_limits

        messages = conversation(rounds=4, tool_chars=300)
        before = deepcopy(messages)
        manage_context(
            messages,
            limits=make_limits(
                soft_tokens=10,
                hard_tokens=80,
                keep_recent_tokens=60,
            ),
            complete=lambda _system, _user: "SUMMARY",
        )
        self.assertEqual(messages, before)


if __name__ == "__main__":
    unittest.main()
