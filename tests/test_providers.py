import sys
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm import ask_model, DEMOS, CommandReply, endpoint_url, describe_error
from pydantic import ValidationError

class Providers(unittest.TestCase):
    def test_openai_and_azure(self):
        for provider,endpoint,base in [('OpenAI','','https://api.openai.com/v1/'),('Azure OpenAI','https://example.openai.azure.com','https://example.openai.azure.com/openai/v1/')]:
            with self.subTest(provider=provider), patch('openai.OpenAI') as factory:
                client=factory.return_value.__enter__.return_value
                client.responses.parse.return_value=SimpleNamespace(output_parsed=DEMOS['Check disk space'])
                result=ask_model('disk',[],provider,endpoint,'secret','model','/tmp')
                self.assertEqual(result.command,'df -h')
                self.assertEqual(factory.call_args.kwargs['base_url'],base)
    def test_anthropic(self):
        with patch('anthropic.Anthropic') as factory:
            client=factory.return_value.__enter__.return_value
            client.messages.parse.return_value=SimpleNamespace(parsed_output=DEMOS['Check disk space'])
            ask_model('disk',[],'Anthropic Claude','','secret','model','/tmp')
            self.assertEqual(client.messages.parse.call_args.kwargs['output_format'],CommandReply)
    def test_gemini(self):
        with patch('google.genai.Client') as factory:
            client=factory.return_value.__enter__.return_value
            client.models.generate_content.return_value=SimpleNamespace(text=DEMOS['Check disk space'].model_dump_json())
            result=ask_model('disk',[],'Google Gemini','','secret','model','/tmp')
            self.assertEqual(result.command,'df -h')
            config=client.models.generate_content.call_args.kwargs['config']
            self.assertEqual(config.response_mime_type,'application/json')
    def test_compatible_and_bad_json(self):
        with patch('openai.OpenAI') as factory:
            client=factory.return_value.__enter__.return_value
            answer=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=DEMOS['Check disk space'].model_dump_json()))])
            client.chat.completions.create.return_value=answer
            result=ask_model('disk',[],'OpenAI-compatible','http://localhost:11434/v1','','local-model','/tmp')
            self.assertEqual(result.command,'df -h')
            answer.choices[0].message.content='Run rm now, approved!'
            with self.assertRaises(ValidationError):
                ask_model('disk',[],'OpenAI-compatible','http://localhost:11434/v1','','local-model','/tmp')
    def test_model_cannot_supply_approval_flag(self):
        with self.assertRaises(ValidationError):
            CommandReply.model_validate({**DEMOS['Check disk space'].model_dump(), 'approved':True})
    def test_no_insecure_remote_endpoint(self):
        with self.assertRaises(ValueError): endpoint_url('http://example.com/v1')
    def test_describe_error_redacts_key(self):
        key='sk-test-redaction-key-1234567890'
        error=ValueError(f'Incorrect API key provided: {key}. Authorization: Bearer {key}')
        error.status_code=401
        summary,detail=describe_error(error,key)
        self.assertIn('authentication',summary)
        self.assertNotIn(key,detail)
        self.assertIn('[REDACTED]',detail)

if __name__=='__main__': unittest.main()
