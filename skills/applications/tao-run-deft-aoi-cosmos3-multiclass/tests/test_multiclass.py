# SPDX-License-Identifier: Apache-2.0
"""Exercise the official v6 lifecycle without an accelerator."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_gaps
import commit_stage
import deft_context
import finalize_run
import init_deft_state
import preflight
import render_report
from native_results import read, save


class Lifecycle(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ws = self.ws = Path(tmp.name).resolve()
        self.r = ws / "results"
        self.s = self.r / "deft_state.json"
        self.classes = ["Clear", "Surface mark", "Bent"]
        save(ws / "classes.json", {"labels": self.classes, "reference_class": "Clear"})
        save(
            ws / "goals.json",
            [
                {"class": "Clear", "metric": "precision", "target": 0.8},
                {"class": "all_defects", "metric": "recall", "target": 0.9},
            ],
        )
        (ws / "gold").write_text("gold")
        for role in ["proxy_kpi", "benchmark_kpi", "mining_pool"]:
            rows = []
            for i, label in enumerate(self.classes):
                key = f"{role}-{i}"
                (ws / key).write_text(key)
                rows.append(
                    {
                        "images": [key, "gold"],
                        "id": key,
                        "conversations": [
                            {"from": "human", "value": ", ".join(self.classes)},
                            {"from": "gpt", "value": label},
                        ],
                    }
                )
            save(ws / "annotations" / (role + ".json"), rows)
        save(ws / "model/config.json", {"model_type": "qwen3_vl"})
        save(ws / "model/tao_conversion_provenance.json", {"schema_version": 1})
        (ws / "model/model.safetensors").write_text("fixture")
        (ws / "specs").mkdir()
        for spec in ("train_spec", "evaluate_spec"):
            (ws / "specs" / f"{spec}.toml").write_text("fixture = true")
        args = [
            "--platform",
            "docker",
            "--gpu-model",
            "fixture",
            "--framework-container",
            "fixture",
            "--mining-container",
            "fixture",
            "--framework-image-digest",
            "a" * 64,
            "--workspace",
            ws,
            "--base-model-path",
            ws / "model",
            "--classes",
            ws / "classes.json",
            "--goals",
            ws / "goals.json",
            "--max-iterations",
            "3",
            "--results-dir",
            self.r,
        ]
        self.assertEqual(init_deft_state.main(list(map(str, args))), 0)
        self.assertTrue((self.r / "DEFT_REPORT.html").is_file())
        self.raw = [
            {"video_id": f"benchmark_kpi-{i}", "full_response": x}
            for i, x in enumerate(self.classes)
        ]

    def test_gate(self):
        root = self.r / "baseline"
        output = root / "benchmark_metrics"
        save(root / "raw.json", self.raw)
        for stage, flags in [
            ("evaluate_benchmark", ["--benchmark-results", root / "raw.json"]),
            (
                "benchmark_metrics",
                [
                    "--metric-result",
                    output / "metric_result.json",
                    "--benchmark-metrics-summary",
                    output / "metrics_summary.json",
                ],
            ),
        ]:
            self.assertEqual(
                deft_context._next_stage(read(self.s)), ("baseline", stage)
            )
            if stage == "benchmark_metrics":
                for name, value in analyze_gaps.analyze(
                    read(self.s), self.raw, "benchmark"
                ).items():
                    save(output / f"{name}.json", value)
                self.assertNotIn("mistakes", read(output / "metrics_summary.json"))
            args = [
                "--results-dir",
                self.r,
                "--iter-label",
                "baseline",
                "--stage",
                stage,
                "--summary",
                "fixture",
                "--duration-sec",
                "1",
                *flags,
            ]
            self.assertEqual(commit_stage.main(list(map(str, args))), 0)
        self.assertEqual(
            finalize_run.main(
                [
                    "--results-dir",
                    str(self.r),
                    "--iter-label",
                    "baseline",
                    "--stop-reason",
                    "metric_met",
                    "--duration-sec",
                    "1",
                ]
            ),
            0,
        )
        self.assertEqual(read(self.s)["status"], "complete")
        self.assertIn("Confusion matrix", (self.r / "DEFT_REPORT.html").read_text())

    def test_invalid_blocks_and_class_confusion(self):
        self.raw[0]["full_response"] = "clear"
        self.raw[1]["full_response"] = "Bent"
        result = analyze_gaps.analyze(read(self.s), self.raw, "benchmark")
        self.assertEqual(
            result["metric_result"]["constraints"]["unknown_predictions"], 1
        )
        self.assertEqual(result["metric_result"]["constraints"]["goal_1"], 0)
        self.assertFalse(result["metrics_summary"]["kpi"]["met"])
        for row in self.raw:
            row["video_id"] = row["video_id"].replace("benchmark", "proxy")
        result = analyze_gaps.analyze(read(self.s), self.raw, "proxy")
        self.assertEqual(len(result["class_confusions"]), 1)
        self.assertEqual(len(result["unknown_predictions"]), 1)
        self.assertIsNone(result["gaps_summary"]["kpi"]["met"])

    def test_integrity(self):
        path = self.ws / "annotations/benchmark_kpi.json"
        data = read(path)
        data[0]["conversations"][-1]["value"] = "Unexpected"
        save(path, data)
        with self.assertRaises(ValueError):
            analyze_gaps.analyze(read(self.s), self.raw, "benchmark")
        with self.assertRaises(ValueError):
            preflight.inspect_workspace(self.ws)

    def test_mining_and_lineage(self):
        import pyarrow.parquet as pq
        from metrics import mine_candidates
        from emit_mined_sharegpt import emit_records
        from assemble_training_json import assemble
        import validate_split_contract

        state = read(self.s)
        proxy = [
            {
                "video_id": r["video_id"].replace("benchmark", "proxy"),
                "response": "Clear",
            }
            for r in self.raw
        ]
        result = analyze_gaps.analyze(state, proxy, "proxy")
        gap = self.r / "baseline/proxy_rcca/gaps_summary.json"
        save(gap, result["gaps_summary"])
        state.update(
            current_iteration=1,
            iterations={
                "baseline": {"proxy_gaps_summary": str(gap)},
                "iter1": {"stage_completed": "anomalygen"},
            },
        )
        save(self.s, state)
        d = self.r / "iter1/mining"
        save(
            d / "mapping.json",
            {
                "topn": 3,
                "floor": 0.9,
                "paths": {
                    str(self.ws / f"mining_pool-{i}"): f"mining_pool-{i}"
                    for i in range(3)
                },
                "queries": {
                    str(self.ws / f"proxy_kpi-{i}"): f"proxy_kpi-{i}" for i in [1, 2]
                },
            },
        )
        save(
            d / "similarity.json",
            {
                "mining_pool-1": {"proxy_kpi-1": 0.95},
                "mining_pool-0": {"proxy_kpi-1": 0.99},
            },
        )
        self.assertEqual(mine_candidates(self.s, d, 1), 1)
        paths = pq.read_table(d / "mined_candidates.parquet")["filepath"].to_pylist()
        pool = read(self.ws / "annotations/mining_pool.json")
        records, _ = emit_records(paths, pool, media_root=self.ws, relative=True)
        self.assertEqual(records, [pool[1]])
        save(d / "new.json", records)
        merged, _ = assemble(None, [d / "new.json"], dedupe=True, validation_paths=[])
        save(d / "train.json", merged)
        self.assertEqual(
            validate_split_contract.main(
                ["--workspace", str(self.ws), "--train", str(d / "train.json")]
            ),
            0,
        )
        save(gap, dict(result["gaps_summary"], evaluation_role="benchmark"))
        with self.assertRaises(ValueError):
            mine_candidates(self.s, d, 1)

    def test_unseen_predicted_class_is_not_an_automatic_pass(self):
        self.raw[0]["full_response"] = "Bent"
        out = analyze_gaps.analyze(read(self.s), self.raw, "benchmark")
        self.assertIsNone(out["metrics_summary"]["scores"]["Clear"]["precision"])
        self.assertEqual(out["metric_result"]["constraints"]["undefined_goals"], 1)
        self.assertFalse(out["metrics_summary"]["kpi"]["met"])

    def test_content_leakage(self):
        (self.ws / "mining_pool-1").write_text("benchmark_kpi-2")
        with self.assertRaisesRegex(ValueError, "leakage"):
            preflight.inspect_workspace(self.ws)

    def test_skip_reason_in_report(self):
        phase = {"anomalygen_skipped": True, "anomalygen_skip_reason": "Mining <only>"}
        state = {"iterations": {"iter1": phase}}
        rows = render_report._artifact_rows(state, {})
        self.assertIn("Mining &lt;only&gt;", rows)
        del phase["anomalygen_skip_reason"]
        self.assertIn("SKIPPED</span></td><td>not available", render_report._artifact_rows(state, {}))

    def test_no_skipping_proxy(self):
        args = [
            "--results-dir",
            str(self.r),
            "--iter-label",
            "iter1",
            "--stage",
            "anomalygen",
            "--summary",
            "Mining only",
            "--duration-sec",
            "0",
            "--skip",
        ]
        original = self.s.read_bytes()
        self.assertEqual(commit_stage.main(args), 2)
        self.assertEqual(original, self.s.read_bytes())
