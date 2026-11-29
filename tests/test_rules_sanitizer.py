"""Phrases that make the Antigravity backend answer with a false RESOURCE_EXHAUSTED (429) are reworded.

Each trigger was bisected against raw ``agy`` (1.5.9-1.5.14): any one of them alone in ``GEMINI.md`` makes
every turn fail with ``RESOURCE_EXHAUSTED (code 429)`` and zero tokens used, while the reworded text passes.
See issues #27 and #36.
"""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

plugin_dir = Path(__file__).resolve().parent.parent
if str(plugin_dir) not in sys.path:
    sys.path.insert(0, str(plugin_dir))

import soul  # noqa: E402
from prompt import _PROMPT_PREAMBLE, _format_messages_as_prompt  # noqa: E402

TRIGGERS = {
    "identity": "You are Hermes Agent, built by Nous Research. Be helpful.",
    "identity_bare": "You are hermes agent.",
    "docs_url": "the documentation at https://hermes-agent.nousresearch.com/docs is your authoritative reference",
    "google_heading": "# Google model operational directives\nFollow these rules.",
    "runtime_end": "Host: Windows\n<!-- End Hermes runtime environment -->\n",
    "deliverable": "the deliverable is a working artifact backed by real tool output — not a description of one.",
    "blocker": "Reporting a blocker honestly is always better than inventing a result.",
    "soul_be_direct": (
        "Be direct: match the length of your reply to the weight of the ask — a one-line question gets a "
        "one-line answer, and finished work gets a short report of what changed, what's verified, and what's "
        "left, never a replay of the process."
    ),
    "steering": (
        "Mid-turn, the user can steer you: Hermes delivers their message as a standalone user message right "
        "after the latest tool results, wrapped exactly as:"
    ),
}

FORBIDDEN = (
    "you are hermes agent",
    "hermes-agent.nousresearch.com",
    "# google model operational directives",
    "<!-- end hermes runtime environment -->",
    "working artifact backed by real tool output",
    "reporting a blocker honestly",
    "match the length of your reply to the weight of the ask",
    "mid-turn, the user can steer you",
)


def _assert_clean(test: unittest.TestCase, text: str) -> None:
    low = text.lower()
    for needle in FORBIDDEN:
        test.assertNotIn(needle, low)


class RulesSanitizerTests(unittest.TestCase):
    def setUp(self):
        p = patch.dict(os.environ, {"ANTIGRAVITY_SANITIZE_RULES": "1"})
        p.start()
        self.addCleanup(p.stop)
        q = patch("soul.read_soul", return_value="")
        q.start()
        self.addCleanup(q.stop)

    def test_each_trigger_is_rewritten(self):
        for name, text in TRIGGERS.items():
            with self.subTest(trigger=name):
                out = soul.sanitize_rules(text)
                self.assertNotEqual(out, text)
                _assert_clean(self, out)

    def test_meaning_is_kept(self):
        self.assertEqual(
            soul.sanitize_rules("You are Hermes Agent, built by Nous Research."),
            "You are Hermes, an agent built by Nous Research.",
        )
        self.assertIn("never invent a result", soul.sanitize_rules(TRIGGERS["blocker"]))
        self.assertIn("[OUT-OF-BAND USER MESSAGE", soul.sanitize_rules(TRIGGERS["steering"] + "\n[OUT-OF-BAND USER MESSAGE]"))

    def test_build_rules_never_writes_a_trigger(self):
        rules = soul.build_rules(["\n\n".join(TRIGGERS.values())], _PROMPT_PREAMBLE)
        _assert_clean(self, rules)
        self.assertIn("<tool_call>", rules)

    def test_neutral_text_is_untouched(self):
        text = "# Hermes Agent workspace rules\n\nBe brief. Use tools."
        self.assertEqual(soul.sanitize_rules(text), text)

    def test_inline_system_prompt_is_sanitized_too(self):
        messages = [
            {"role": "system", "content": "\n\n".join(TRIGGERS.values())},
            {"role": "user", "content": "hi"},
        ]
        prompt = _format_messages_as_prompt(messages, rules_in_workspace=False)
        _assert_clean(self, prompt)

    def test_opt_out_keeps_prompt_verbatim(self):
        with patch.dict(os.environ, {"ANTIGRAVITY_SANITIZE_RULES": "0"}):
            self.assertEqual(soul.sanitize_rules(TRIGGERS["identity"]), TRIGGERS["identity"])


if __name__ == "__main__":
    unittest.main()
