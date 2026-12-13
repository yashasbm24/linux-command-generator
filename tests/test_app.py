import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from executor import run_command
from streamlit.testing.v1 import AppTest

class ExecutorTests(unittest.TestCase):
    def test_output_and_exit(self):
        result=run_command('printf hello; printf error >&2; exit 3','/tmp')
        self.assertEqual(result['output'],'helloerror')
        self.assertEqual(result['exit_code'],3)
    def test_syntax_does_not_execute(self):
        with tempfile.TemporaryDirectory() as cwd:
            result=run_command('touch marker; if',cwd)
            self.assertFalse(Path(cwd,'marker').exists())
            self.assertIn('Syntax error',result['status'])
    def test_timeout(self):
        result=run_command('sleep 10','/tmp',timeout=.15)
        self.assertEqual(result['status'],'Timed out')
    def test_output_limit(self):
        result=run_command('head -c 100000 /dev/zero','/tmp')
        self.assertEqual(len(result['output']),65536)
        self.assertTrue(result['truncated'])
    def test_secrets_not_in_child_env(self):
        with patch.dict(os.environ,{'AZURE_OPENAI_API_KEY':'test-secret'}):
            result=run_command('printf "%s" "${AZURE_OPENAI_API_KEY-unset}"','/tmp')
            self.assertEqual(result['output'],'unset')
    def test_multi_step_script_runs_in_order(self):
        with tempfile.TemporaryDirectory() as cwd:
            result=run_command('mkdir proj\ntouch proj/a\nls proj',cwd)
            self.assertEqual(result['exit_code'],0)
            self.assertEqual(result['output'].strip(),'a')
    def test_multi_step_script_stops_at_first_failure(self):
        with tempfile.TemporaryDirectory() as cwd:
            result=run_command('mkdir proj\ncd missing\ntouch proj/after',cwd)
            self.assertNotEqual(result['exit_code'],0)
            self.assertTrue(Path(cwd,'proj').is_dir())
            self.assertFalse(Path(cwd,'proj','after').exists())

class InterfaceTests(unittest.TestCase):
    def make_app(self):
        app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py')).run()
        self.assertFalse(app.exception)
        app.radio(key='mode').set_value('Demo').run()
        app.selectbox(key='destination').set_value('Bash with output in this app').run()
        return app
    def click(self,app,label):
        next(b for b in app.button if b.label==label).click().run()
        self.assertFalse(app.exception)
    def test_approval_once(self):
        with patch('executor.dispatch_tool',return_value={'output':'ok','status':'Finished','exit_code':0,'truncated':False}) as execute:
            app=self.make_app()
            self.click(app,'Propose demo command')
            execute.assert_not_called()
            self.click(app,'Approve and execute')
            execute.assert_called_once()
            app.run()
            execute.assert_called_once()
            self.assertIsNone(app.session_state['pending'])
    def test_multi_step_demo_is_one_approval(self):
        with patch('executor.dispatch_tool',return_value={'output':'ok','status':'Finished','exit_code':0,'truncated':False}) as execute:
            app=self.make_app()
            next(s for s in app.selectbox if s.label=='Fixed demo examples').set_value('Create a folder with a Python venv').run()
            self.click(app,'Propose demo command')
            self.assertTrue(any('Multi-step script: 3 lines' in i.value for i in app.info))
            execute.assert_not_called()
            self.click(app,'Approve and execute')
            execute.assert_called_once()
            self.assertEqual(execute.call_args.args[1]['command'].count('\n'),2)
    def test_reject_and_context_change(self):
        with patch('executor.dispatch_tool') as execute:
            app=self.make_app()
            self.click(app,'Propose demo command')
            self.click(app,'Reject / revise')
            self.assertIsNone(app.session_state['pending'])
            self.click(app,'Propose demo command')
            app.text_input(key='cwd').set_value('/tmp').run()
            self.assertIsNone(app.session_state['pending'])
            execute.assert_not_called()
    def test_switch_provider_clears_secrets_chat_and_approval(self):
        app=self.make_app()
        app.text_input(key='api_key').set_value('test-secret').run()
        self.click(app,'Propose demo command')
        app.selectbox(key='provider').set_value('Google Gemini').run()
        self.assertEqual(app.text_input(key='api_key').value,'')
        self.assertEqual(app.session_state['messages'],[])
        self.assertIsNone(app.session_state['pending'])
    def test_conversational_yes_does_not_execute(self):
        from llm import DEMOS
        with patch('llm.ask_model', return_value=DEMOS['Check disk space']), patch('executor.dispatch_tool') as execute:
            app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py')).run()
            app.selectbox(key='provider').set_value('Google Gemini').run()
            app.chat_input[0].set_value('disk space').run()
            app.chat_input[0].set_value('yes').run()
            execute.assert_not_called()
            self.assertIsNotNone(app.session_state['pending'])
    def test_azure_fields_and_missing_config(self):
        app=AppTest.from_file(str(Path(__file__).resolve().parents[1]/'app.py')).run()
        self.assertEqual(app.text_input(key='api_key').proto.type,1)
        app.chat_input[0].set_value('Show disk space').run()
        self.assertTrue(app.error)
        self.assertIsNone(app.session_state['pending'])

if __name__=='__main__': unittest.main()
