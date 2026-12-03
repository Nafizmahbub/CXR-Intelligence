import ast
import copy
import unittest
from pathlib import Path
from unittest.mock import patch
from backend.comparison import load_comparison, metric_labels, top_three_labels

ROOT = Path(__file__).resolve().parents[1]
TREE = ast.parse((ROOT / "app.py").read_text(encoding="utf-8"))
MODELS = next(ast.literal_eval(node.value) for node in TREE.body
              if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "MODELS" for t in node.targets))

class ComparisonTests(unittest.TestCase):
    def test_audited_sources_and_leaders(self):
        rows, error = load_comparison(MODELS)
        self.assertIsNone(error)
        self.assertEqual(len(rows), 8)
        self.assertEqual(metric_labels(rows), {
            "ConvNeXtV2 + MaxViT + Qwen-3B": "Highest BLEU-4",
            "BioMedCLIP + DistilGPT2": "Highest CIDEr"})

    def test_dropdown_top_three_uses_bleu4(self):
        rows, error = load_comparison(MODELS)
        self.assertIsNone(error)
        self.assertEqual(top_three_labels(rows, "BLEU-4"), {
            "ConvNeXtV2 + MaxViT + Qwen-3B": "Best Model",
            "BioMedCLIP + Qwen-3B": "2nd Best Model",
            "ConvNeXtV2 + Qwen-3B": "3rd Best Model"})
        tied = [{"model": "a", "BLEU-4": .2},
                {"model": "b", "BLEU-4": .2},
                {"model": "c", "BLEU-4": .1}]
        self.assertEqual(top_three_labels(tied, "BLEU-4"), {
            "a": "Best Model (tie)", "b": "Best Model (tie)", "c": "3rd Best Model"})
        self.assertEqual(top_three_labels([], "BLEU-4"), {})
        with self.assertRaises(ValueError):
            top_three_labels(rows, "unknown")

    def test_changed_predictions_and_scores_fail_closed(self):
        original = Path.read_bytes
        for changed in ("test_predictions.csv", "results.json", "protocol.json"):
            def read(path, changed=changed):
                data = original(path)
                return data + b" " if path.name == changed else data
            with self.subTest(changed=changed), patch.object(Path, "read_bytes", read):
                rows, error = load_comparison(MODELS)
                self.assertEqual(rows, [])
                self.assertIsNotNone(error)

    def test_ties_are_explicit(self):
        rows = [{"model": "a", "BLEU-4": .2, "CIDEr": .3},
                {"model": "b", "BLEU-4": .2, "CIDEr": .1}]
        labels = metric_labels(rows)
        self.assertEqual(labels["a"], "Highest BLEU-4 (tie) / Highest CIDEr")
        self.assertEqual(labels["b"], "Highest BLEU-4 (tie)")
        self.assertEqual(metric_labels([]), {})

if __name__ == "__main__":
    unittest.main()
