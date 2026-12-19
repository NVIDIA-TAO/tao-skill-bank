# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Offline fixture. No GPU training or measured model performance."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
from metrics import evaluate
from preflight import inspect_workspace

LABELS = ["OK", "NG BUBBLE", "NG PARTICLE"]
GOALS = [
    {"class": "Normal", "metric": "precision", "target": 0.98},
    {"class": "all_defects", "metric": "recall", "target": 0.90},
    {"class": "Normal", "metric": "recall", "target": 0.8},
]


def write(file, data):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(data))
    return file


def workspace(ws):
    (ws / "images/golden/images").mkdir(parents=True)
    (ws / "images/golden/images/g.pgm").write_bytes(b"P5\n1 1\n255\n\x00")
    for i, name in enumerate(["proxy_kpi", "benchmark_kpi", "mining_pool"]):
        rows = []
        for j, label in enumerate(LABELS):
            tag = name + str(j)
            aoi = "images/" + tag + ".pgm"
            (ws / aoi).write_bytes(b"P5\n1 1\n255\n" + bytes([1 + i * 3 + j]))
            rows.append(
                {
                    "id": tag,
                    "images": [aoi, "images/golden/images/g.pgm"],
                    "conversations": [
                        {
                            "from": "human",
                            "value": "Return OK, NG BUBBLE or NG PARTICLE.",
                        },
                        {"from": "gpt", "value": label},
                    ],
                }
            )
        write(ws / "annotations" / (name + ".json"), rows)


class TestLoop(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.ws = Path(temp.name)
        self.out = self.ws / "run"
        workspace(self.ws)

    def cli(self, *args, success=True):
        p = subprocess.run(
            [sys.executable, SCRIPTS / "deft.py", "--results", self.out, *args],
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(p.returncode == 0, success, p.stderr + p.stdout)
        return p.stdout

    def test_contract(self):
        self.assertEqual(inspect_workspace(self.ws)["roles"]["mining"]["records"], 3)
        f = self.ws / "annotations/mining_pool.json"
        data = json.loads(f.read_text())
        data[0]["images"][0] = "images/proxy_kpi0.pgm"
        write(f, data)
        with self.assertRaisesRegex(ValueError, "leakage"):
            inspect_workspace(self.ws)
        data[0]["conversations"][-1]["value"] = "NG"
        write(f, data)
        with self.assertRaisesRegex(ValueError, "UPPERCASE_CODE"):
            inspect_workspace(self.ws)

    def test_invalid(self):
        rows = json.loads((self.ws / "annotations/proxy_kpi.json").read_text())
        r = evaluate(
            rows,
            {"proxy_kpi0": "NG BUBBLE", "proxy_kpi1": "NG PARTICLE"},
            LABELS,
            GOALS,
        )
        self.assertIsNone(r["scores"]["OK"]["precision"])
        self.assertFalse(r["passed"])
        self.assertEqual(r["invalid"], 1)
        self.assertEqual(r["scores"]["NG BUBBLE"]["recall"], 0)

    def test_resume_and_report(self):
        self.cli(
            "init",
            "--workspace",
            self.ws,
            "--goals",
            write(self.ws / "goals", GOALS),
            "--iterations",
            "2",
        )
        self.cli("init", "--workspace", self.ws, success=False)
        pred = {f"proxy_kpi{i}": x for i, x in enumerate(["OK", "OK", "NG BUBBLE"])}
        self.cli("proxy", "--predictions", write(self.ws / "proxy", pred))
        self.assertIn("mine", self.cli("status"))
        for i in (1, 2):
            d = self.out / f"iter{i}"
            sims = {
                f"images/mining_pool{j}.pgm": {f"proxy_kpi{j}": 0.9} for j in [1, 2]
            }
            self.cli(
                "mine", "--similarity", write(self.ws / "sim", sims), "--limit", "1"
            )
            self.assertEqual(
                len(json.loads((d / "assemble/train.json").read_text())), i
            )
            self.cli("train", "--checkpoint", d / "train/missing", success=False)
            write(d / "train/fixture/.metadata", {})
            write(d / "train/fixture/0.distcp", {"fixture": True})
            self.cli("train", "--checkpoint", d / "train/fixture")
            pred[f"proxy_kpi{i}"] = LABELS[i]
            self.cli("proxy", "--predictions", write(self.ws / "proxy", pred))
        final = {
            f"benchmark_kpi{i}": x
            for i, x in enumerate(["OK", "NG PARTICLE", "NG PARTICLE"])
        }
        self.cli("benchmark", "--predictions", write(self.ws / "bench", final))
        self.cli("report")
        state = json.loads((self.out / "deft_state.json").read_text())
        self.assertEqual(state["status"], "complete")
        self.assertFalse(state["benchmark"]["passed"])
        self.assertEqual(state["best_label"], "iter2")
        html = (self.out / "DEFT_REPORT.html").read_text()
        self.assertIn("Benchmark · 未達標", html)
        self.assertIn("benchmark_kpi1", html)
        self.assertIn(
            "committed=benchmark next=complete", (self.out / "run.log").read_text()
        )
        self.cli("proxy", "--predictions", self.ws / "proxy", success=False)

    def test_framework_contract(self):
        import tomllib

        from render_cfw_evaluate import build_config
        from render_cfw_sft import render_profile
        from submit_cfw_evaluate import validate_config
        from submit_cfw_train import validate_submission_config

        paths = {
            "annotation_path": str(self.ws / "annotations/proxy_kpi.json"),
            "media_root": str(self.ws),
            "model_path": str(self.ws),
        }
        cfg = build_config(**paths, results_dir=str(self.out))
        validate_config(cfg, self.ws)
        self.assertEqual(cfg["generation"]["max_tokens"], 32)
        self.assertIn("defect code", cfg["dataset"]["system_prompt"])
        for profile in ["smoke", "full"]:
            train = tomllib.loads(
                render_profile(profile, **paths, run_name="unit", train_records=3)
            )
            validate_submission_config(train)
            self.assertEqual(train["custom"]["annotation_mode"], "typed_okng")

    def test_seed_and_control(self):
        dcp = self.ws / "seed"
        write(dcp / ".metadata", {})
        write(dcp / "0.distcp", {"fixture": True})
        ids = write(self.ws / "initial.json", ["mining_pool0"])
        self.cli(
            "init",
            "--workspace",
            self.ws,
            "--goals",
            write(self.ws / "goals", GOALS),
            "--initial-ids",
            ids,
            "--checkpoint",
            dcp,
            "--sampling",
            "random",
        )
        self.cli(
            "proxy",
            "--predictions",
            write(
                self.ws / "p",
                {"proxy_kpi0": "OK", "proxy_kpi1": "OK", "proxy_kpi2": "NG BUBBLE"},
            ),
        )
        self.cli("mine", "--limit", "1")
        train = json.loads((self.out / "iter1/assemble/train.json").read_text())
        self.assertEqual(len({row["id"] for row in train}), 2)
        self.assertEqual(train[0]["id"], "mining_pool0")
        self.assertEqual(
            json.loads((self.out / "deft_state.json").read_text())["best"], str(dcp)
        )

    def test_early_success(self):
        self.cli(
            "init", "--workspace", self.ws, "--goals", write(self.ws / "goals", GOALS)
        )
        for stage, name in [("proxy", "proxy_kpi"), ("benchmark", "benchmark_kpi")]:
            self.cli(
                stage,
                "--predictions",
                write(
                    self.ws / "values", {f"{name}{i}": x for i, x in enumerate(LABELS)}
                ),
            )
        self.assertFalse((self.out / "iter1").exists())
        self.assertIn("Benchmark · 達標", (self.out / "DEFT_REPORT.html").read_text())
