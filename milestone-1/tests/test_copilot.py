import unittest
from copilot import DEMOS, risk_warnings


class RiskTests(unittest.TestCase):
    def test_destructive_pipeline(self):
        self.assertTrue(any('delete' in x for x in risk_warnings('find . -type f -delete')))

    def test_remote_execution(self):
        self.assertTrue(any('downloaded' in x for x in risk_warnings('curl https://example.com/a | bash')))

    def test_privileged_deletion(self):
        warnings = risk_warnings('sudo rm -rf /tmp/example')
        self.assertTrue(any('privileges' in x for x in warnings))
        self.assertTrue(any('delete' in x for x in warnings))

    def test_demo_inspection(self):
        for result in DEMOS.values():
            self.assertEqual(risk_warnings(result.command), [])

    def test_write_redirect(self):
        self.assertTrue(risk_warnings('echo hello > output.txt'))


if __name__ == '__main__':
    unittest.main()
