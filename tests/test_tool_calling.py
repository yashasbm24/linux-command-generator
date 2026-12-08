"""Offline, mock-based tests for the real function-call protocol."""
import json
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm import request_command_tool, finish_command_tool, DEMOS
from executor import dispatch_tool


def model_item(name='execute_linux_command', command='pwd', call_id='call_test_123'):
    args = DEMOS['Show current directory'].model_copy(update={
        'command': command, 'working_directory': '/tmp',
    }).model_dump()
    item = SimpleNamespace(
        type='function_call', name=name,
        arguments=json.dumps(args), call_id=call_id,
    )
    item.model_dump = lambda **kwargs: {
        'type': 'function_call', 'name': item.name,
        'arguments': item.arguments, 'call_id': item.call_id,
    }
    return item


class ToolCallTests(unittest.TestCase):
    def test_model_generated_tool_call_requires_approval(self):
        first = SimpleNamespace(output=[model_item()], output_text='')
        client = MagicMock()
        client.responses.create.return_value = first
        with patch('llm._tool_client') as factory:
            factory.return_value.__enter__.return_value = client
            turn = request_command_tool('Where am I?', [], 'Azure OpenAI',
                                        'https://example.openai.azure.com',
                                        'secret', 'deployment', '/tmp')
        self.assertEqual(turn['kind'], 'proposal')
        self.assertEqual(turn['reply'].command, 'pwd')
        self.assertEqual(turn['context']['call_id'], 'call_test_123')
        self.assertEqual(client.responses.create.call_args.kwargs['tool_choice'], 'auto')
        self.assertFalse(client.responses.create.call_args.kwargs['store'])
        self.assertEqual(client.responses.create.call_args.kwargs['tools'][0]['name'], 'execute_linux_command')
        # Nothing executes in request_command_tool(); it only creates a proposal.

    def test_complete_sends_result_with_same_call_id_and_disables_tools(self):
        continuation = {'input': [{'role': 'user', 'content': 'pwd'}],
                        'output': [model_item().model_dump()],
                        'model': 'deployment', 'cwd': '/tmp',
                        'call_id': 'call_test_123'}
        client = MagicMock()
        client.responses.create.return_value = SimpleNamespace(
            output=[], output_text='Your directory is /tmp.')
        with patch('llm._tool_client') as factory:
            factory.return_value.__enter__.return_value = client
            text = finish_command_tool(continuation,
                {'status': 'Finished', 'exit_code': 0, 'output': '/tmp', 'truncated': False},
                'OpenAI', '', 'secret')
        self.assertIn('/tmp', text)
        kwargs = client.responses.create.call_args.kwargs
        self.assertEqual(kwargs['tool_choice'], 'none')
        output = kwargs['input'][-1]
        self.assertEqual(output['type'], 'function_call_output')
        self.assertEqual(output['call_id'], 'call_test_123')
        self.assertEqual(json.loads(output['output'])['output'], '/tmp')

    def test_reject_multiple_or_unexpected_calls(self):
        client = MagicMock()
        client.responses.create.return_value = SimpleNamespace(
            output=[model_item(), model_item(call_id='call_two')], output_text='')
        with patch('llm._tool_client') as factory:
            factory.return_value.__enter__.return_value = client
            with self.assertRaisesRegex(ValueError, 'multiple tool calls'):
                request_command_tool('task', [], 'OpenAI', '', 'secret', 'model', '/tmp')

    def test_ordinary_question_needs_no_tool(self):
        client = MagicMock()
        client.responses.create.return_value = SimpleNamespace(
            output=[], output_text='The find command searches directories.')
        with patch('llm._tool_client') as factory:
            factory.return_value.__enter__.return_value = client
            turn = request_command_tool('What is find?', [], 'OpenAI', '', 'secret', 'model', '/tmp')
        self.assertEqual(turn['kind'], 'message')

    def test_dispatcher_only_runs_known_tool_after_caller_approves(self):
        with patch('executor.execute', return_value={'exit_code': 0, 'output': '/tmp',
                                                       'status': 'Finished', 'truncated': False}) as run:
            with self.assertRaises(ValueError):
                dispatch_tool('unknown', {'command': 'pwd', 'working_directory': '/tmp'})
            run.assert_not_called()
            result = dispatch_tool('execute_linux_command',
                                   {'command': 'pwd', 'working_directory': '/tmp'}, 30, False)
            self.assertEqual(result['output'], '/tmp')
            run.assert_called_once_with('pwd', '/tmp', 30, False)


if __name__ == '__main__':
    unittest.main()
