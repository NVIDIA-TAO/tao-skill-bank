# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cfw_eval_patch import apply_qwen3_vl_patch_embed_compat
from native_results import answers, matches
from metrics import evaluate, select


class NativeTests(unittest.TestCase):
    def test_exact_join(self):
        rows = [{"id": "01"}, {"id": "1"}]
        out = [
            {"video_id": "1", "response": None, "gt": "Clean"},
            {
                "video_id": "01",
                "full_response": "Abrasion",
                "response": "Defect",
                "gt": "Clean",
            },
        ]
        self.assertEqual(answers(rows, out), {"1": None, "01": "Abrasion"})
        for bad in (out[:1], out * 2, out + [{"video_id": "a"}]):
            with self.assertRaises(ValueError):
                answers(rows, bad)
        with self.assertRaises(KeyError):
            answers(rows, [{"video_id": "1", "gt": "Clean"}])

    def test_cosines(self):
        sources = [
            {"filepath": "a", "embedding": [3, 0]},
            {"filepath": "b", "embedding": [0, 4]},
        ]
        target = [{"filepath": "q", "embedding": [2, 0]}]
        args = (target, sources, {"a": "x", "b": "y"}, {"q": "01"}, 2, 0.9)
        self.assertEqual(matches(sources, *args), {"x": {"01": 1.0}})
        for wrong in ([0, 0], [1, float("nan")], [1]):
            sources[0]["embedding"] = wrong
            with self.assertRaises(ValueError):
                matches(sources, *args)

    def test_bridge(self):
        fn = Mock(return_value=True)
        model = SimpleNamespace(config=SimpleNamespace(model_type="qwen3_vl"))
        with patch.dict(
            sys.modules,
            {
                "cosmos_framework.model.generator.qwen3_vl_compat": SimpleNamespace(
                    apply_qwen3_vl_patch_embed_compat=fn
                )
            },
        ):
            self.assertTrue(apply_qwen3_vl_patch_embed_compat(model, "auto"))
        fn.assert_called_once_with(model, model_type="qwen3_vl", mode="auto")

    def test_arbitrary_classes(self):
        labels = ["Pass", "Bright spot", "Stain"]
        rows = [
            {"id": str(i), "conversations": [{"value": label}]}
            for i, label in enumerate(labels)
        ]
        goals = [{"class": "all_defects", "metric": "recall", "target": 0.90}]
        scores = evaluate(
            rows, dict(zip(["0", "1", "2"], labels)), labels, goals, "Pass"
        )
        self.assertTrue(scores["passed"])
        scores = evaluate(
            rows, {"0": None, "1": "Pass", "2": "Bright spot"}, labels, goals, "Pass"
        )
        self.assertFalse(scores["passed"])
        self.assertEqual(scores["invalid"], 1)
        self.assertEqual(scores["scores"]["Pass"]["precision"], 0)
        pool = [dict(r, images=[r["id"]]) for r in rows]
        self.assertEqual(
            [
                r["path"]
                for r in select(
                    scores,
                    pool,
                    set(),
                    3,
                    {"0": {"2": 1.0}, "1": {"1": 0.9}, "2": {"2": 1}},
                    "Pass",
                )
            ],
            ["1", "2"],
        )
