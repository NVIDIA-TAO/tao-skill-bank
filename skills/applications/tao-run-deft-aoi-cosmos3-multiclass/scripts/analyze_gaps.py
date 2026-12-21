#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Score exact class names. Only Proxy errors are available for routing."""

import argparse
import hashlib
import json
from pathlib import Path

from metrics import INVALID, evaluate
from native_results import answers, read, save
from metric_contract import result_passes


def analyze(state, raw, role):
    cfg = state["config"]
    annotation = Path(cfg["annotations"][role])
    if (
        hashlib.sha256(annotation.read_bytes()).hexdigest()
        != cfg["annotation_hashes"][role]
    ):
        raise ValueError(f"{role} annotations have changed")
    rows = read(annotation)
    labels, ref = cfg["labels"], cfg["reference_class"]
    predictions = answers(rows, raw)
    result = evaluate(rows, predictions, labels, cfg["goals"], ref)
    mistakes = result.pop("mistakes")
    groups = {
        name: []
        for name in (
            "false_accepts",
            "false_rejects",
            "class_confusions",
            "unknown_predictions",
        )
    }
    for error in mistakes:
        actual, predicted = error["actual"], error["predicted"]
        if predicted == INVALID:
            key = "unknown_predictions"
        elif predicted == ref:
            key = "false_accepts"
        elif actual == ref:
            key = "false_rejects"
        else:
            key = "class_confusions"
        groups[key].append(error)
    values = {}
    undefined = 0
    for index, goal in enumerate(cfg["goals"]):
        targets = (
            [k for k in labels if k != ref]
            if goal["class"] == "all_defects"
            else [goal["class"]]
        )
        observed = [result["scores"][k][goal["metric"]] for k in targets]
        # The official metric contract requires numbers. Undefined values
        # always fail a separate constraint and stay null in the class table.
        undefined += observed.count(None)
        values[f"goal_{index}"] = min(0 if x is None else x for x in observed)
    metric = dict(
        name="goal_0",
        value=values["goal_0"],
        unit="",
        samples=len(rows),
        parseable_samples=len(rows) - result["invalid"],
        unknown_samples=result["invalid"],
        constraints=dict(
            unknown_predictions=result["invalid"],
            undefined_goals=undefined,
            **{k: v for k, v in values.items() if k != "goal_0"},
        ),
        metrics=dict(accuracy=1 - len(mistakes) / len(rows), **values),
        counts={key: len(items) for key, items in groups.items()},
        scores=result["scores"],
        confusion=result["confusion"],
    )
    passed, _ = result_passes(state["metric_contract"], metric)
    if result.pop("passed") != passed:
        raise ValueError("State contract and class goals disagree")
    summary = dict(
        result,
        **metric,
        evaluation_role=role,
        aggregate_only=role == "benchmark",
        kpi={
            "gate_eligible": role == "benchmark",
            "met": passed if role == "benchmark" else None,
        },
    )
    if role == "benchmark":
        return {"metrics_summary": summary, "metric_result": metric}
    return dict(
        gaps_summary=dict(summary, mistakes=mistakes), mistakes=mistakes, **groups
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--state", type=Path, required=True)
    p.add_argument("--results-json", type=Path, required=True)
    p.add_argument("--evaluation-role", choices=("proxy", "benchmark"), required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args()
    try:
        output = analyze(
            read(args.state), read(args.results_json), args.evaluation_role
        )
        for name, payload in output.items():
            save(args.output_dir / f"{name}.json", payload)
        print(json.dumps(next(iter(output.values()))["counts"]))
    except (KeyError, TypeError, ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
