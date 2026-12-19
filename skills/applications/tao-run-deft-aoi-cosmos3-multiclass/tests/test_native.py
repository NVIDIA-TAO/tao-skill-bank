# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cfw_eval_patch import apply_qwen3_vl_patch_embed_compat
from native_results import answers, matches
from metrics import evaluate, rank


class NativeTests(unittest.TestCase):
    def test_exact_join(self):
        rows = [{"id": "01"}, {"id": "1"}]
        out = [{"video_id": "1", "response": None, "gt": "OK"},
               {"video_id": "01", "full_response": "NG X", "response": "ng", "gt": "OK"}]
        self.assertEqual(answers(rows, out), {"1": None, "01": "NG X"})
        for bad in (out[:1], out * 2, out + [{"video_id": "a"}]):
            with self.assertRaises(ValueError):
                answers(rows, bad)
        with self.assertRaises(KeyError):
            answers(rows, [{"video_id": "1", "gt": "OK"}])

    def test_cosines(self):
        sources = [{"filepath": "a", "embedding": [3, 0]},
                   {"filepath": "b", "embedding": [0, 4]}]
        target = [{"filepath": "q", "embedding": [2, 0]}]
        args = (target, sources, {"a": "x", "b": "y"}, {"q": "01"}, 2, .9)
        self.assertEqual(matches(sources, *args), {"x": {"01": 1.0}})
        for wrong in ([0, 0], [1, float("nan")], [1]):
            sources[0]["embedding"] = wrong
            with self.assertRaises(ValueError):
                matches(sources, *args)

    def test_bridge(self):
        fn = Mock(return_value=True)
        model = SimpleNamespace(config=SimpleNamespace(model_type="qwen3_vl"))
        with patch.dict(sys.modules, {"cosmos_framework.model.generator.qwen3_vl_compat":
                                      SimpleNamespace(apply_qwen3_vl_patch_embed_compat=fn)}):
            self.assertTrue(apply_qwen3_vl_patch_embed_compat(model, "auto"))
        fn.assert_called_once_with(model, model_type="qwen3_vl", mode="auto")

    def test_kpi_boundaries(self):
        labels = ["OK", "NG A", "NG B"]
        rows = [{"id": str(i), "conversations": [{"value": label}]}
                for i, label in enumerate(["OK"] * 75 + ["NG A"] * 15 + ["NG B"] * 15)]
        goals = [{"class": "Normal", "metric": "precision", "target": .98},
                 {"class": "all_defects", "metric": "recall", "target": .9},
                 {"class": "Normal", "metric": "recall", "target": .8}]
        pred = {r["id"]: r["conversations"][0]["value"] for r in rows}
        pred.update({str(i): None for i in range(15)})
        pred["75"] = "OK"
        good = evaluate(rows, pred, labels, goals)
        self.assertTrue(good["passed"])
        self.assertEqual(good["scores"]["OK"]["precision"], 60 / 61)
        pred["76"] = "NG B"
        bad = evaluate(rows, pred, labels, goals)
        self.assertFalse(bad["passed"])
        self.assertGreater(rank(good), rank(bad))
