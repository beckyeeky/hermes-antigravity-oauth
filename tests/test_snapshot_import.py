"""Regression: provider hooks must work after Hermes drops the plugin's generated package.

Hermes imports a $HERMES_HOME plugin from a frozen snapshot under a generated module name
(``_hermes_user_provider_<digest>_<dir>_<fingerprint>``, see ``providers.plugin_reload``) and
later removes that name from ``sys.modules`` and/or the snapshot directory. A relative import
executed lazily inside a hook (``from .client import ...``) then fails with
``No module named '<generated>.client'``, so every request through the provider errors out.
"""

import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx

plugin_dir = Path(__file__).resolve().parent.parent

# Hermetic: never let provider discovery pick up a host-installed copy.
_home = tempfile.TemporaryDirectory(prefix="agy_test_home_")
os.environ["HERMES_HOME"] = _home.name

try:
    import providers  # noqa: F401
except ImportError:
    raise unittest.SkipTest(
        "Skipping test_snapshot_import.py: 'providers' module from Hermes Agent not found in PYTHONPATH."
    )

MODULE_NAME = "_hermes_user_provider_0123456789_antigravity_oauth_snapshot0001"


def _load_from_snapshot():
    """Import the plugin like Hermes does, then drop the package name and the snapshot."""
    snapshot = Path(tempfile.mkdtemp(prefix="agy_snapshot_")) / "antigravity-oauth"
    shutil.copytree(plugin_dir, snapshot, ignore=shutil.ignore_patterns(
        "tests", ".git", ".venv", ".hermes-agent", "node_modules", "__pycache__"))
    spec = importlib.util.spec_from_file_location(
        MODULE_NAME, snapshot / "__init__.py", submodule_search_locations=[str(snapshot)])
    assert spec and spec.loader  # noqa: S101 — test bootstrap
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = pkg
    spec.loader.exec_module(pkg)
    for name in [m for m in sys.modules if m == MODULE_NAME or m.startswith(MODULE_NAME + ".")]:
        del sys.modules[name]
    shutil.rmtree(snapshot.parent)
    return pkg


class SnapshotImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pkg = _load_from_snapshot()
        cls.profile = cls.pkg.antigravity_profile

    def test_create_client_after_snapshot_removed(self):
        with self.profile.create_client() as client:
            self.assertEqual(type(client).__name__, "AntigravityClient")

    def test_nonstream_completion_after_snapshot_removed(self):
        client_module = self.pkg._agy_client
        with patch.object(client_module, "is_authenticated", return_value=True), \
                patch.dict(os.environ, {"ANTIGRAVITY_WORKSPACE_RULES": "0"}):
            for is_worker in (True, False):
                with self.subTest(is_worker=is_worker), self.profile.create_client() as client:
                    if not is_worker:
                        self.assertTrue(client._worker_lock.acquire(blocking=False))
                    proc = MagicMock()
                    proc.poll.return_value = 0
                    proc.stderr = io.StringIO("")
                    proc.stdout = io.StringIO(json.dumps({
                        "event": "result",
                        "result": {"status": "SUCCESS", "response": "ok"},
                    }) + "\n")
                    with patch.object(client_module.subprocess, "Popen", return_value=proc), \
                            patch.object(client_module, "AntigravityStream", wraps=client_module.AntigravityStream) as make_stream:
                        completion = client.chat.completions.create(
                            messages=[
                                {"role": "system", "content": "Test inlined rules."},
                                {"role": "user", "content": "Hello."},
                            ],
                            stream=False,
                            timeout=httpx.Timeout(connect=3, read=900, write=30, pool=4),
                        )
                    self.assertEqual(completion.choices[0].message.content, "ok")
                    self.assertEqual(make_stream.call_args.kwargs["timeout"], 900.0)

    def test_structured_timeout_fallback(self):
        resolve = self.pkg._agy_client._stream_timeout_seconds
        self.assertEqual(resolve(httpx.Timeout(connect=3, read=None, write=30, pool=4)), 30.0)
        self.assertEqual(resolve(httpx.Timeout(None)), 300.0)
        self.assertEqual(resolve(42), 42.0)

    def test_setup_status_after_snapshot_removed(self):
        with patch.object(self.pkg._agy_auth, "probe", return_value={"available": True}) as probe:
            self.assertEqual(self.profile.setup_status(), {"available": True})
        probe.assert_called_once_with()

    def test_fetch_models_after_snapshot_removed(self):
        with patch.object(self.pkg._agy_client, "resolve_agy_command", return_value="agy"), \
             patch.object(subprocess, "run") as run:
            run.return_value.returncode = 0
            run.return_value.stdout = "gemini-x-high\tGemini X (High)\n"
            self.assertEqual(self.profile.fetch_models(), ["gemini-x-high"])

    def test_fetch_account_usage_after_snapshot_removed(self):
        with patch.object(self.pkg._agy_usage, "fetch_usage_report", return_value=None):
            self.assertIsNone(self.profile.fetch_account_usage())

    def test_live_reasoning_projection_after_snapshot_removed(self):
        with patch.object(self.pkg._agy_live_reasoning, "ensure_registered") as ensure:
            _, top_level = self.profile.build_api_kwargs_extras(model="claude-x", session_id="s1")
        ensure.assert_called_once_with()
        self.assertEqual(top_level.get("_agy_session_id"), "s1")


if __name__ == "__main__":
    unittest.main()
