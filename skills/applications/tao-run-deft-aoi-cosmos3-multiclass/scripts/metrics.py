# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Strict multi-class evaluation. Missing or invalid output counts as a miss."""

import math

INVALID = "INVALID"


def evaluate(records, predictions, labels, goals, reference_class):
    """Map evaluation IDs to exact final answers. First goal is the objective."""
    labels = sorted(labels)
    if INVALID in labels or len(set(labels)) != len(labels) or not goals:
        raise ValueError("invalid labels or empty goals")
    rows = {r["id"]: r for r in records}
    if len(rows) != len(records) or not rows:
        raise ValueError("empty evaluation or duplicate IDs")
    if set(predictions) != rows.keys():
        raise ValueError("missing or unknown prediction IDs")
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
            group_labels = [k for k in labels if k != reference_class]
            if not group_labels or goal.get("aggregation", "min") != "min":
                raise ValueError("use min for all_defects")
        else:
            group_labels = [group]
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
    result = {
        "scores": scores,
        "confusion": matrix,
        "checks": checks,
        "passed": all(item["pass"] for item in checks),
        "mistakes": mistakes,
        "invalid": sum(line[INVALID] for line in matrix.values()),
    }
    result["passed"] = result["passed"] and result["invalid"] == 0
    return result


def select(result, pool, used, limit, similarity, reference_class):
    """Select unused records by error priority and visual similarity to Proxy errors.

    similarity[pool AOI path][proxy id] is a precomputed cosine score.
    """
    if limit <= 0:
        raise ValueError("Expected a positive sample budget")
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
            priority = (
                3 if e["predicted"] == reference_class else 2 if truth in unmet else 1
            )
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


def mine_candidates(state_path, directory, limit):
    """Materialize the class filter before the official filepath history filter."""
    import hashlib
    from pathlib import Path
    import pyarrow as pa
    import pyarrow.parquet as pq
    from deft_context import _next_stage
    from native_results import read, save
    from validate_sharegpt import resolve_image

    state = read(state_path)
    label, stage = _next_stage(state)
    if stage != "data_mining":
        raise ValueError("Expected the data_mining stage")
    cfg = state["config"]
    previous = "baseline" if label == "iter1" else f"iter{int(label[4:]) - 1}"
    phase = state["iterations"][previous]
    gaps = read(Path(phase["proxy_gaps_summary"]))
    if gaps["evaluation_role"] != "proxy":
        raise ValueError("Expected Proxy evidence")
    media = Path(cfg["media_root"])
    pool_file = Path(cfg["annotations"]["mining"])
    if (
        hashlib.sha256(pool_file.read_bytes()).hexdigest()
        != cfg["annotation_hashes"]["mining"]
    ):
        raise ValueError("Mining annotations have changed")
    pool = read(pool_file)
    past = read(Path(phase["combined_training_json"])) if previous != "baseline" else []
    used = {resolve_image(r["images"][0], media) for r in past}
    unused = [r for r in pool if resolve_image(r["images"][0], media) not in used]
    mapping = read(directory / "mapping.json")
    if (
        mapping["topn"] != min(cfg["mining"]["top_k_per_target"], len(unused))
        or mapping["floor"] != cfg["mining"]["min_similarity"]
        or set(mapping["queries"].values()) != {e["id"] for e in gaps["mistakes"]}
        or set(mapping["paths"].values()) != {r["images"][0] for r in unused}
    ):
        raise ValueError(
            "Mapping does not match the Proxy errors, unused pool or run parameters"
        )
    matches = read(directory / "similarity.json")
    selection = select(gaps, unused, set(), limit, matches, cfg["reference_class"])
    if not selection:
        raise ValueError(
            "No eligible matches. Inspect Proxy IDs, similarity floor and history"
        )
    paths = [str(resolve_image(row["path"], media)) for row in selection]
    save(directory / "selected.json", selection)
    pq.write_table(
        pa.table({"filepath": paths}), directory / "mined_candidates.parquet"
    )
    return len(paths)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(
        description="Select unused matching classes for the current stage"
    )
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--limit", type=int, required=True)
    args = parser.parse_args()
    print(mine_candidates(args.state, args.directory, args.limit))
