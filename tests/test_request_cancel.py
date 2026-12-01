"""Offline Hermes abort integration: real pipes/processes, no agy or login."""

import contextlib
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from agent.client_lifecycle import ClientLifecycleMixin
import client as client_module


# A persistent process waits for the next input after a successful result;
# a one-shot waits for EOF on stdin. A stalled request leaves stdout open.
CHILD = r'''
import json
import sys
import time

persistent = '--input-format' in sys.argv
while True:
    if persistent:
        line = sys.stdin.readline()
        if not line:
            break
        text = json.loads(line)['message']['content']
    else:
        text = sys.stdin.read()
    if 'stall' in text:
        time.sleep(60)
    print(json.dumps({'event': 'result', 'result': {
        'status': 'SUCCESS', 'response': 'clean reply', 'conversation_id': 'clean-id',
    }}), flush=True)
    if not persistent:
        break
'''


def messages(text):
    return [{'role': 'user', 'content': text}]


class ObservedStdout:
    def __init__(self, pipe):
        self.pipe = pipe
        self.entered = threading.Event()
        self.returned = threading.Event()

    def readline(self):
        self.entered.set()
        try:
            return self.pipe.readline()
        finally:
            self.returned.set()


class RequestCancellationTests(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        script = Path(tmp, 'fake_agy.py')
        script.write_text(CHILD, encoding='utf-8')
        # No discovery of real auth files and no credential-bearing environment
        # passed to the script. Retain only the Windows loader's required path.
        def setup(cwd):
            gemini = Path(cwd, 'test-gemini')
            gemini.mkdir()
            return cwd, gemini

        self.enterContext(patch.object(client_module, 'setup_isolated_home', setup))
        self.enterContext(patch.object(client_module, 'is_authenticated', return_value=True))
        env = {k: os.environ[k] for k in ('SYSTEMROOT',) if k in os.environ}
        self.enterContext(patch.object(client_module.AntigravityClient, '_child_env', return_value=env))
        popen = client_module.subprocess.Popen

        def close_pipe(pipe):
            # A failed stdin write may leave buffered bytes that close flushes.
            with contextlib.suppress(BrokenPipeError):
                pipe.close()

        def spawn(argv, **kwargs):
            # Python requires its script before any agy-specific switches.
            if str(script) in argv:
                proc = popen([argv[0], str(script), *(arg for arg in argv[1:] if arg != str(script))], **kwargs)
                for pipe in (proc.stdin, proc.stdout, proc.stderr):
                    self.addCleanup(close_pipe, pipe)
                self.addCleanup(client_module.AntigravityClient._terminate_process, proc)
                return proc
            return popen(argv, **kwargs)

        self.enterContext(patch.object(client_module.subprocess, 'Popen', side_effect=spawn))
        self.client = self.enterContext(client_module.AntigravityClient(
            cwd=tmp, command=sys.executable, args=[str(script)],
        ))
        self.host = ClientLifecycleMixin()

    def turn(self, text, *, streaming=True):
        result = self.client.chat.completions.create(
            messages=messages(text), stream=streaming, timeout=20,
        )
        if streaming:
            self.addCleanup(result.close)
        return result

    def abort(self):
        # The same Hermes wrapper used for cross-thread user interrupts.
        self.host._abort_request_openai_client(self.client, reason='interrupt_abort')

    def start_read(self, stream):
        pipe = stream.proc.stdout
        observed = ObservedStdout(pipe)
        stream.proc.stdout = observed
        outcomes = []

        def consume():
            try:
                outcomes.append(list(stream))
            except Exception as exc:
                outcomes.append(exc)

        thread = threading.Thread(target=consume, daemon=True)
        thread.start()
        self.assertTrue(observed.entered.wait(3), 'stdout read never began')
        self.assertFalse(observed.returned.is_set(), (
            stream.proc.stderr.read() if stream.proc.poll() is not None else 'stdout was not pending'
        ))
        return observed, thread, outcomes

    def test_hermes_interrupt_stops_pending_worker_and_oneshot_reads(self):
        worker, oneshot = self.turn('stall worker'), self.turn('stall oneshot')
        self.assertTrue(worker.is_worker)
        self.assertFalse(oneshot.is_worker)
        readers = [self.start_read(s) for s in (worker, oneshot)]
        self.abort()
        for stream, (observed, thread, outcomes) in zip((worker, oneshot), readers):
            self.assertTrue(observed.returned.wait(3), 'Hermes abort left stdout blocked')
            thread.join(3)
            self.assertFalse(thread.is_alive(), 'request thread did not exit')
            self.assertIsNotNone(stream.proc.poll())
            self.assertEqual(len(outcomes), 1)
            self.assertIsInstance(outcomes[0], RuntimeError)
            self.assertIn('context canceled', str(outcomes[0]))
        self.assertFalse(self.client.is_closed)
        self.assertFalse(self.client._active_processes)
        result = self.turn('next turn', streaming=False)
        self.assertEqual(result.choices[0].message.content, 'clean reply')
        self.assertIsNot(self.client._worker_proc, worker.proc)

    def test_unconsumed_stream_cannot_release_or_kill_replacement(self):
        old = self.turn('stall old')
        self.abort()  # no iteration or stream.close() before the next request
        current = self.turn('stall replacement')
        self.assertTrue(current.is_worker, 'canceled, unconsumed stream pinned the worker slot')
        self.assertIsNot(current.proc, old.proc)
        self.assertIsNotNone(old.proc.poll())
        with self.assertRaisesRegex(RuntimeError, 'context canceled'):
            next(old)
        self.assertIs(self.client._worker_proc, current.proc)
        self.assertIsNone(current.proc.poll())
        concurrent = self.turn('clean one-shot')
        self.assertFalse(concurrent.is_worker, 'stale cleanup released the replacement lock')
        self.assertTrue(any(c.choices and c.choices[0].delta.content == 'clean reply' for c in concurrent))

    def test_abort_during_worker_preparation_does_not_retry_after_broken_pipe(self):
        saved = client_module.ThinkingReader.before_request
        affected = []

        def before_request(*args):
            if not affected:
                affected.append(self.client._worker_proc)
                self.abort()
            return saved(*args)

        with patch.object(client_module.ThinkingReader, 'before_request', side_effect=before_request):
            with self.assertRaisesRegex(RuntimeError, 'context canceled'):
                self.turn('stall old')
        old, = affected
        self.assertIsNotNone(old.poll())
        self.assertIsNone(self.client._worker_proc, 'stale setup respawned a worker')
        new = self.turn('stall replacement')
        self.assertTrue(new.is_worker)
        self.assertIsNot(new.proc, old)
        self.assertIsNone(new.proc.poll())
    def test_nonstream_collection_cannot_release_a_subsequent_workers_lock(self):
        collect = client_module.collect_stream_completion
        subsequent = []

        def collect_then_start_next(*args, **kwargs):
            result = collect(*args, **kwargs)
            subsequent.append(self.turn('stall next owner'))
            return result

        with patch.object(client_module, 'collect_stream_completion', side_effect=collect_then_start_next):
            result = self.turn('first turn', streaming=False)
        self.assertEqual(result.choices[0].message.content, 'clean reply')
        self.assertTrue(subsequent[0].is_worker)
        concurrent = self.turn('concurrent request')
        self.assertFalse(concurrent.is_worker, 'old collector released the next owner\'s lock')

    def test_abort_during_oneshot_setup_terminates_child_before_stream_exists(self):
        self.turn('stall worker')  # force the next request down the one-shot path
        saved = client_module.ThinkingReader.before_request
        live_children = []

        def abort_before_stdin(*args):
            live_children.extend(self.client._active_processes)
            self.abort()
            return saved(*args)

        with patch.object(client_module.ThinkingReader, 'before_request', side_effect=abort_before_stdin):
            with self.assertRaisesRegex(RuntimeError, 'context canceled'):
                self.turn('stall one-shot')
        self.assertEqual(len(live_children), 2, 'one-shot must be registered before stdin')
        self.assertTrue(all(proc.poll() is not None for proc in live_children))
        self.assertFalse(self.client._active_processes)


if __name__ == '__main__':
    unittest.main()
