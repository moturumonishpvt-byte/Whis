import unittest
import dataclasses
from app.ui.facade import WHISApplication, ChatReply
from app.ai.model_manager import ModelRegistry
from app.vision import VisionEngine

class TestEndToEndConversationalIntelligence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = WHISApplication()
        cls.app.settings = dataclasses.replace(cls.app.settings, use_server=True)

    def test_01_identity_natural(self):
        reply = self.app.chat('who are you?')
        self.assertTrue(reply.success)
        self.assertIn(reply.model_id, ['lfm2.5-230m', 'assistant', 'primary_conversation', 'lfm230m', 'lfm2.5-350m', 'qwen2.5-coder-1.5b'])
        self.assertTrue(any(word in reply.text.lower() for word in ['whis', 'ai', 'assistant', 'language model']))
        self.assertNotIn('internal reasoning', reply.text.lower())

    def test_02_follow_up_conversation(self):
        r1 = self.app.chat('What is a calculator?')
        self.assertTrue(r1.success)
        self.assertIn('calculator', r1.text.lower())
        r2 = self.app.chat('Give me an example.')
        self.assertTrue(r2.success)
        self.assertNotIn("What's on your mind?", r2.text)
        self.assertNotIn("How can I support you today?", r2.text)

    def test_03_context_cpu_and_ram(self):
        r1 = self.app.chat('Explain what a CPU does.')
        self.assertTrue(r1.success)
        self.assertIn('cpu', r1.text.lower())
        r2 = self.app.chat('What about RAM?')
        self.assertTrue(r2.success)
        self.assertTrue(any(term in r2.text.lower() for term in ['ram', 'memory', 'cpu', 'store', 'fast']))

    def test_04_mathematics(self):
        r = self.app.chat('What is 15 multiplied by 8?')
        self.assertTrue(r.success)
        self.assertIn('120', r.text)

    def test_05_manual_mode_exact_dispatch(self):
        r = self.app.chat('Write a python function to add two numbers', model_id='lfm2.5-230m', manual_mode=True)
        self.assertTrue(r.success)
        self.assertEqual(r.model_id, 'lfm2.5-230m')

    def test_06_manual_mode_rejects_unknown(self):
        with self.assertRaises(Exception) as cm:
            self.app.chat('Hello', model_id='nonexistent_model_xyz', manual_mode=True)
        self.assertIn('Unknown model', str(cm.exception))

    def test_07_vision_rejection_for_text_model(self):
        reg = ModelRegistry()
        m = reg.get('lfm2.5-230m')
        self.assertNotIn('vision', m.capabilities)
        self.assertNotIn('ocr', m.capabilities)

    def test_08_no_generic_greeting_on_errors(self):
        from app.ui.window import sanitize_assistant_text
        sanitized = sanitize_assistant_text('Error: model failed')
        self.assertNotIn("What's on your mind?", sanitized)

if __name__ == '__main__':
    unittest.main()
