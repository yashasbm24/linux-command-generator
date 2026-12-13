"""Opt-in live integration tests that call the real provider APIs.

These tests are skipped unless LIVE_LLM_TESTS=1 is set AND the provider's
credentials and model ID are present in the environment. They never execute a
generated command: they only check that each adapter in llm.py can talk to the
real API and returns a valid, non-empty CommandReply.

Live calls use your API keys and may incur provider charges.

    LIVE_LLM_TESTS=1 OPENAI_API_KEY=... OPENAI_MODEL=... \\
        python -m unittest tests.test_live_providers -v

See the "Live provider tests" section of README.md for every variable.
"""
import os
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm import (CommandReply, ask_model, describe_error, finish_command_tool,
                 list_gemini_models, request_command_tool)

LIVE = os.environ.get('LIVE_LLM_TESTS') == '1'
TASK = 'Show how much disk space is free on each mounted filesystem.'
CWD = '/tmp'


def env(*names):
    """Return the values of names, or None if live tests are off or any is unset."""
    values = [os.environ.get(name, '').strip() for name in names]
    return values if LIVE and all(values) else None


def needs(*names):
    return unittest.skipUnless(
        env(*names), 'set LIVE_LLM_TESTS=1 and ' + ', '.join(names))


class LiveCase(unittest.TestCase):
    def call(self, fn, *args, key=''):
        """Run a live call, re-raising with secrets redacted on failure."""
        try:
            return fn(*args)
        except Exception as error:  # noqa: BLE001 - surface a redacted diagnostic
            summary, detail = describe_error(error, key)
        # Fail outside the except block so the original exception, whose
        # message may contain the key, is not chained into the traceback.
        self.fail(f'{summary}\n{detail}')

    def assert_proposal(self, reply):
        self.assertIsInstance(reply, CommandReply)
        self.assertTrue(reply.command.strip(), 'model returned an empty command')
        self.assertIn(reply.risk, ('low', 'medium', 'high'))
        # A disk-space request should be answered with df (or similar), not a
        # destructive command. This guards against wildly wrong prompting.
        self.assertNotRegex(reply.command, r'\brm\b|\bmkfs\b|\bdd\b')


class LiveStructuredReplies(LiveCase):
    """ask_model(): the structured-JSON proposal path, one test per provider."""

    @needs('OPENAI_API_KEY', 'OPENAI_MODEL')
    def test_openai(self):
        key, model = env('OPENAI_API_KEY', 'OPENAI_MODEL')
        self.assert_proposal(self.call(
            ask_model, TASK, [], 'OpenAI', '', key, model, CWD, key=key))

    @needs('ANTHROPIC_API_KEY', 'ANTHROPIC_MODEL')
    def test_anthropic(self):
        key, model = env('ANTHROPIC_API_KEY', 'ANTHROPIC_MODEL')
        # History that starts with an assistant turn exercises the
        # user-first normalization in the Anthropic adapter.
        history = [{'role': 'assistant', 'content': 'Hi, what should I do?'},
                   {'role': 'user', 'content': 'I am on Ubuntu.'}]
        self.assert_proposal(self.call(
            ask_model, TASK, history, 'Anthropic Claude', '', key, model, CWD, key=key))

    @needs('GEMINI_API_KEY', 'GEMINI_MODEL')
    def test_gemini(self):
        key, model = env('GEMINI_API_KEY', 'GEMINI_MODEL')
        self.assert_proposal(self.call(
            ask_model, TASK, [], 'Google Gemini', '', key, model, CWD, key=key))

    @needs('GEMINI_API_KEY')
    def test_gemini_model_listing(self):
        (key,) = env('GEMINI_API_KEY')
        names = self.call(list_gemini_models, key, key=key)
        self.assertTrue(names, 'no generateContent models listed for this key')
        model = os.environ.get('GEMINI_MODEL', '').strip()
        if model:
            self.assertIn(model.removeprefix('models/'), names)

    @needs('AZURE_OPENAI_API_KEY', 'AZURE_OPENAI_ENDPOINT', 'AZURE_OPENAI_DEPLOYMENT')
    def test_azure_openai(self):
        key, endpoint, deployment = env(
            'AZURE_OPENAI_API_KEY', 'AZURE_OPENAI_ENDPOINT', 'AZURE_OPENAI_DEPLOYMENT')
        self.assert_proposal(self.call(
            ask_model, TASK, [], 'Azure OpenAI', endpoint, key, deployment, CWD, key=key))

    @needs('OPENAI_COMPATIBLE_BASE_URL', 'OPENAI_COMPATIBLE_MODEL')
    def test_openai_compatible(self):
        base, model = env('OPENAI_COMPATIBLE_BASE_URL', 'OPENAI_COMPATIBLE_MODEL')
        key = os.environ.get('OPENAI_COMPATIBLE_API_KEY', '')
        self.assert_proposal(self.call(
            ask_model, TASK, [], 'OpenAI-compatible', base, key, model, CWD, key=key))


class LiveToolCalling(LiveCase):
    """request_command_tool() + finish_command_tool() round trip.

    The command is NOT executed. A synthetic result is returned to the model
    with the real call_id, which checks that replaying the stored output items
    (store=False, encrypted reasoning) is accepted by the API.
    """

    FAKE_RESULT = {
        'status': 'Completed', 'exit_code': 0, 'truncated': False,
        'output': 'Filesystem Size Used Avail Use% Mounted on\n/dev/sda1 50G 20G 30G 40% /',
    }

    def round_trip(self, provider, endpoint, key, model):
        first = self.call(request_command_tool, TASK, [], provider, endpoint,
                          key, model, CWD, key=key)
        self.assertEqual(first['kind'], 'proposal',
                         f'expected a function_call, got text: {first.get("text")!r}')
        self.assert_proposal(first['reply'])
        self.assertTrue(first['context']['call_id'])
        summary = self.call(finish_command_tool, first['context'], self.FAKE_RESULT,
                            provider, endpoint, key, key=key)
        self.assertIsInstance(summary, str)
        self.assertTrue(summary.strip())

    @needs('OPENAI_API_KEY', 'OPENAI_MODEL')
    def test_openai_tool_round_trip(self):
        key, model = env('OPENAI_API_KEY', 'OPENAI_MODEL')
        self.round_trip('OpenAI', '', key, model)

    @needs('AZURE_OPENAI_API_KEY', 'AZURE_OPENAI_ENDPOINT', 'AZURE_OPENAI_DEPLOYMENT')
    def test_azure_tool_round_trip(self):
        key, endpoint, deployment = env(
            'AZURE_OPENAI_API_KEY', 'AZURE_OPENAI_ENDPOINT', 'AZURE_OPENAI_DEPLOYMENT')
        self.round_trip('Azure OpenAI', endpoint, key, deployment)


class LiveErrorReporting(LiveCase):
    """A bad key must map to the authentication message without leaking it.

    Redaction itself is checked deterministically, offline, in
    tests/test_providers.py; this test checks the real API's error shape.
    """

    BAD_KEY = 'sk-live-test-invalid-key-0000000000000000'

    # OPENAI_API_KEY is only the opt-in signal; the request uses BAD_KEY.
    @needs('OPENAI_API_KEY', 'OPENAI_MODEL')
    def test_openai_bad_key_is_reported_and_redacted(self):
        _, model = env('OPENAI_API_KEY', 'OPENAI_MODEL')
        with self.assertRaises(Exception) as caught:
            ask_model(TASK, [], 'OpenAI', '', self.BAD_KEY, model, CWD)
        summary, detail = describe_error(caught.exception, self.BAD_KEY)
        self.assertIn('authentication', summary)
        self.assertNotIn(self.BAD_KEY, detail)


if __name__ == '__main__':
    unittest.main()
