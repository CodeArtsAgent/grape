import json
import unittest

from src.domains.runtime.engine.pi import PiRuntime


class TestPiStreamRecovery(unittest.TestCase):
    def parse(self, **frame):
        return PiRuntime().parse_output(json.dumps(frame))

    def test_session_header(self):
        self.assertEqual(self.parse(type='session', id='session-1')['sessionID'], 'session-1')

    def test_text_delta(self):
        frame = dict(type='text_delta', delta='hello')
        self.assertEqual(self.parse(type='message_update', assistantMessageEvent=frame)['text'], 'hello')

    def test_retry_is_not_final_failure(self):
        frames = [dict(role='assistant', stopReason='error', errorMessage='model failed')]
        self.assertNotEqual(self.parse(type='agent_end', messages=frames, willRetry=True)['type'], 'error')
        self.assertEqual(self.parse(type='agent_end', messages=frames, willRetry=False)['type'], 'error')
        self.assertEqual(self.parse(type='agent_settled', aborted=True)['type'], 'error')

    def test_process_exit_zero_without_terminal_is_failure(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        from src.domains.runtime.agents.executor import stream_agent

        with TemporaryDirectory(prefix='pi-terminal-') as work:
            binary = Path(work, 'pi')
            for settled in (False, True):
                frames = ['{"type":"session","id":"fixture"}',
                          '{"type":"message_update","assistantMessageEvent":{"type":"text_delta","delta":"partial"}}']
                if settled:
                    frames.append('{"type":"agent_settled","aborted":false}')
                binary.write_text("#!/bin/sh\ncat >/dev/null\ncat <<'END'\n" + '\n'.join(frames) + '\nEND\nexit 0\n')
                binary.chmod(0o700)
                with patch.object(PiRuntime, 'binary', str(binary)), patch.object(PiRuntime, 'get_env', return_value={}), patch.object(PiRuntime, 'prepare_env', return_value=None):
                    events = list(stream_agent('fixture', work, backend_name='pi', max_exec_seconds=12))
                done = next(payload for kind, payload in reversed(events) if kind == 'done')
                self.assertEqual(done['exit_code'], 0 if settled else 1)
