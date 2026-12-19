# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Strict multi-class evaluation. Missing or invalid output counts as a miss."""

import math

INVALID = "INVALID"


def evaluate(records, predictions, labels, goals):
    """Map evaluation IDs to exact final answers. First goal is the objective."""
    labels = sorted(labels)
    if INVALID in labels or len(set(labels)) != len(labels) or not goals:
        raise ValueError("invalid labels or empty goals")
    rows = {r["id"]: r for r in records}
    if len(rows) != len(records) or not rows:
        raise ValueError("empty evaluation or duplicate IDs")
    if set(predictions) - rows.keys():
        raise ValueError("unknown prediction IDs")
    matrix = {x: dict.fromkeys(labels + [INVALID], 0) for x in labels}
    mistakes = []
    for key, row in rows.items():
        turn = row["conversations"][-1]
        actual = turn.get("value", turn.get("content"))
        if actual not in matrix:
            raise ValueError(f"unknown truth label {actual}")
        value = predictions.get(key)
        predicted = value.strip() if isinstance(value, str) else INVALID
        if predicted not in labels:
            predicted = INVALID
        matrix[actual][predicted] += 1
        if actual != predicted:
            mistakes.append({"id": key, "actual": actual, "predicted": predicted})
    scores = {}
    for label, counts in matrix.items():
        tp = counts[label]
        support = sum(counts.values())
        positive = sum(line[label] for line in matrix.values())
        scores[label] = {
            "tp": tp,
            "support": support,
            "predicted": positive,
            "precision": tp / positive if positive else None,
            "recall": tp / support if support else None,
            "f1": 2 * tp / (support + positive) if support + positive else None,
        }
    checks = []
    for goal in goals:
        metric, target = goal["metric"], goal["target"]
        if metric not in {"precision", "recall", "f1"} or not 0 <= target <= 1:
            raise ValueError(f"invalid KPI {goal}")
        if goal.get("operator", ">=") != ">=":
            raise ValueError("only >= is supported")
        group = goal["class"]
        if group == "all_defects":
            group_labels = [k for k in labels if k != "OK"]
            if not group_labels or goal.get("aggregation", "min") != "min":
                raise ValueError("use min for all_defects")
        else:
            group_labels = ["OK" if group.lower() == "normal" else group]
        for key in group_labels:
            if key not in scores or not scores[key]["support"]:
                raise ValueError(f"cannot score {key}: missing evaluation examples")
            value = scores[key][metric]
            checks.append(
                {
                    "class": key,
                    "metric": metric,
                    "target": target,
                    "value": value,
                    "pass": value is not None and value >= target,
                    "gap": max(0, target - value) if value is not None else 1.0,
                }
            )
    return {
        "scores": scores,
        "confusion": matrix,
        "checks": checks,
        "passed": all(item["pass"] for item in checks),
        "mistakes": mistakes,
        "invalid": sum(line[INVALID] for line in matrix.values()),
    }


def rank(result):
    goal, *constraints = result["checks"]
    unmet = [item["gap"] for item in constraints if not item["pass"]]
    primary = goal["value"] if goal["value"] is not None else -1
    scores = result["scores"]
    worst = min((v["recall"] or 0 for k, v in scores.items() if k != "OK"), default=0)
    return (
        not unmet,
        -max(unmet, default=0),
        -sum(unmet),
        primary,
        worst,
        scores["OK"]["recall"] or 0,
    )


def select(result, pool, used, limit, similarity):
    """Select unused records by error priority and visual similarity to Proxy errors.

    similarity[pool AOI path][proxy id] is a precomputed cosine score.
    """
    errors = result["mistakes"]
    unmet = {k["class"] for k in result["checks"] if not k["pass"]}
    choices = {}
    for row in pool:
        key = row["images"][0]
        if key in used:
            continue
        turn = row["conversations"][-1]
        truth = turn.get("value", turn.get("content"))
        for e in errors:
            if e["actual"] != truth:
                continue
            score = similarity.get(key, {}).get(e["id"])
            if score is None or not math.isfinite(score):
                continue
            priority = 3 if e["predicted"] == "OK" else 2 if truth in unmet else 1
            choices[key] = max(choices.get(key, ()), (priority, score, e["id"]))
    return [
        {
            "path": key,
            "proxy_id": choices[key][2],
            "cosine": choices[key][1],
            "priority": choices[key][0],
        }
        for key in sorted(choices, key=lambda k: (-choices[k][0], -choices[k][1], k))[
            :limit
        ]
    ]
