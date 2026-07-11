import unittest
from spam_mail_detector import preprocess_text, train_and_evaluate
class SpamMailDetectorTests(unittest.TestCase):
    def test_preprocess_text_removes_stopwords_and_lowercases(self):
        text = "Hello THERE, this is a TEST email!"
        cleaned = preprocess_text(text)
        self.assertEqual(cleaned, "hello there test email")
    def test_train_and_evaluate_returns_expected_metrics(self):
        metrics = train_and_evaluate()
        self.assertIn("accuracy", metrics)
        self.assertIn("precision", metrics)
        self.assertIn("f1", metrics)
        self.assertGreaterEqual(metrics["accuracy"], 0.0)
        self.assertLessEqual(metrics["accuracy"], 1.0)
if __name__ == "__main__":
    unittest.main()