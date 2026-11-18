from __future__ import annotations

import base64
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from client import AntigravityClient
from prompt import (
    _format_delta_prompt,
    _format_messages_as_prompt,
    _render_message_content,
)
from stream import AntigravityStream, collect_stream_completion


_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


class _FakeProc:
    def __init__(self, lines: list[str]):
        self.stdout = io.StringIO("".join(line + "\n" for line in lines))
        self.stderr = io.StringIO("")
        self.stdin = io.StringIO()
        self.returncode = 0
        self.pid = 999999

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return 0

    def terminate(self):
        self.returncode = -15

    def kill(self):
        self.returncode = -9


class MultimodalVisionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="agy_mm_test_")
        self.hermes_home = os.path.join(self._tmp.name, "hermes_home")
        os.makedirs(self.hermes_home, exist_ok=True)
        self._old_home = os.environ.get("HERMES_HOME")
        os.environ["HERMES_HOME"] = self.hermes_home

    def tearDown(self):
        if self._old_home is None:
            os.environ.pop("HERMES_HOME", None)
        else:
            os.environ["HERMES_HOME"] = self._old_home
        self._tmp.cleanup()

    def test_data_url_materialization_and_dedup_with_attached_note(self):
        user_img = os.path.join(self._tmp.name, "user_photo.png")
        Path(user_img).write_bytes(_TINY_PNG)
        b64 = base64.b64encode(_TINY_PNG).decode("ascii")

        content = [
            {"type": "text", "text": f"What is in this photo?\n\n[Image attached at: {user_img}]"},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ]
        rendered = _render_message_content(content)
        self.assertEqual(rendered.count("[Image]("), 1, f"Expected single deduplicated [Image] ref, got: {rendered}")
        cache_dir = os.path.join(self.hermes_home, "cache", "agy_media")
        self.assertTrue(os.path.isdir(cache_dir))
        self.assertEqual(len(os.listdir(cache_dir)), 1)

    def test_anthropic_and_responses_image_blocks(self):
        b64 = base64.b64encode(_TINY_PNG).decode("ascii")
        anthropic_msg = [
            {"type": "text", "text": "Describe"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
        ]
        self.assertIn("[Image](", _render_message_content(anthropic_msg))

        responses_msg = [{"type": "input_image", "image_url": f"data:image/png;base64,{b64}"}]
        self.assertIn("[Image](", _render_message_content(responses_msg))

    def test_protocol_injected_only_when_media_present(self):
        plain = _format_messages_as_prompt([{"role": "user", "content": "Hello world"}])
        self.assertNotIn("MEDIA VIEWING PROTOCOL", plain)

        b64 = base64.b64encode(_TINY_PNG).decode("ascii")
        mm_msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}]
        self.assertIn("MEDIA VIEWING PROTOCOL", _format_messages_as_prompt(mm_msgs))
        self.assertIn("MEDIA VIEWING PROTOCOL", _format_delta_prompt(mm_msgs))

    def test_ssrf_and_non_media_local_files_refused(self):
        secret_pem = os.path.join(self._tmp.name, "claw.pem")
        Path(secret_pem).write_text("SECRET")
        self.assertEqual(_render_message_content([{"type": "image_url", "image_url": {"url": secret_pem}}]), "")
        self.assertEqual(_render_message_content([{"type": "image_url", "image_url": {"url": "http://127.0.0.1:8080/a.png"}}]), "")

    def test_client_e2e_writes_settings_permissions_and_cleans_only_cache_on_close(self):
        user_img = os.path.join(self._tmp.name, "keep_me.png")
        Path(user_img).write_bytes(_TINY_PNG)
        b64 = base64.b64encode(_TINY_PNG).decode("ascii")

        fake_events = [
            json.dumps({"event": "init", "conversation_id": "c1", "init": {"model": "gemini-4-carbon-low"}}),
            json.dumps({"event": "result", "result": {"conversation_id": "c1", "status": "SUCCESS", "response": "Seen."}}),
        ]
        fake_proc = _FakeProc(fake_events)

        cli = AntigravityClient(command="agy")
        with patch("client.is_authenticated", return_value=True), patch("subprocess.Popen", return_value=fake_proc):
            resp = cli.chat.completions.create(
                model="gemini-4-carbon-low",
                messages=[
                    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]},
                    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": user_img}}]},
                ],
                stream=False,
            )
            self.assertEqual(resp.choices[0].message.content, "Seen.")

            settings_path = Path(cli._isolated_gemini_dir) / "settings.json"
            self.assertTrue(settings_path.is_file(), "settings.json must be written with media permissions")
            allow = json.loads(settings_path.read_text())["permissions"]["allow"]
            self.assertIn(f"read_file({user_img})", allow)
            self.assertIn(f"view_file({user_img})", allow)

            cache_dir = os.path.join(self.hermes_home, "cache", "agy_media")
            cached_files = [os.path.join(cache_dir, f) for f in os.listdir(cache_dir)]
            self.assertEqual(len(cached_files), 1)
            self.assertTrue(os.path.isfile(cached_files[0]))

        cli.close()
        self.assertFalse(os.path.exists(cached_files[0]), "Plugin-materialized cache file should be deleted on close")
        self.assertTrue(os.path.exists(user_img), "User-owned image file must survive client.close()")

    def test_stream_allows_referenced_media_read_with_parens_unicode_spaces_and_blocks_arbitrary_read(self):
        unicode_img = os.path.join(self._tmp.name, "微信 截图 (1).png")
        Path(unicode_img).write_bytes(_TINY_PNG)
        messages = [{"role": "user", "content": f"[Image attached at: {unicode_img}]\nWhat is this?"}]

        events = [
            json.dumps({"event": "init", "conversation_id": "conv-1", "init": {"model": "gemini-4-carbon-low"}}),
            json.dumps({
                "event": "step_update",
                "step_update": {
                    "conversation_id": "conv-1",
                    "step_index": 1,
                    "state": "ACTIVE",
                    "step_type": "tool",
                    "tool_name": "read_file",
                    "tool_info": {"name": "read_file", "parameters": {"Path": unicode_img}},
                },
            }),
            json.dumps({
                "event": "step_update",
                "step_update": {
                    "conversation_id": "conv-1",
                    "step_index": 2,
                    "state": "ACTIVE",
                    "step_type": "agent_response",
                    "text_delta": "It is a 1x1 pixel image.",
                },
            }),
            json.dumps({
                "event": "result",
                "result": {
                    "conversation_id": "conv-1",
                    "status": "SUCCESS",
                    "response": "It is a 1x1 pixel image.",
                },
            }),
        ]
        proc = _FakeProc(events)
        cli = AntigravityClient(command="agy")
        try:
            tools = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
            st = AntigravityStream(proc=proc, client=cli, model="gemini-4-carbon-low", timeout=10.0, tools=tools, messages=messages)
            comp = collect_stream_completion(st)
            self.assertEqual(comp.choices[0].message.content, "It is a 1x1 pixel image.")
            self.assertIsNone(comp.choices[0].message.tool_calls)

            # Non-media arbitrary file read MUST still be intercepted and re-issued as Hermes tool call
            events_non_media = [
                json.dumps({"event": "init", "conversation_id": "conv-2", "init": {"model": "gemini-4-carbon-low"}}),
                json.dumps({
                    "event": "step_update",
                    "step_update": {
                        "conversation_id": "conv-2",
                        "step_index": 1,
                        "state": "ACTIVE",
                        "step_type": "tool",
                        "tool_name": "view_file",
                        "tool_info": {"name": "view_file", "parameters": {"AbsolutePath": "/etc/hosts"}},
                    },
                }),
            ]
            proc2 = _FakeProc(events_non_media)
            st2 = AntigravityStream(proc=proc2, client=cli, model="gemini-4-carbon-low", timeout=10.0, tools=tools, messages=messages)
            comp2 = collect_stream_completion(st2)
            self.assertIsNotNone(comp2.choices[0].message.tool_calls)
            self.assertEqual(comp2.choices[0].message.tool_calls[0].function.name, "read_file")
        finally:
            cli.close()


if __name__ == "__main__":
    unittest.main()
