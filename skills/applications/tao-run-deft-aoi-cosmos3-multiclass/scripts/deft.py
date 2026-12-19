#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Commit externally produced Framework results to a resumable AOI run."""

import argparse
import fcntl
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from metrics import evaluate, rank, select
from preflight import inspect_workspace
from report import render
from validate_split_contract import validate


def read(path):
    return json.loads(Path(path).read_text())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def log(root, text):
    with (root / "run.log").open("a") as f:
        print(datetime.now(UTC).isoformat(), text, file=f)


def step(args, root):
    statefile = root / "deft_state.json"
    action = args.action
    if action == "init":
        if statefile.exists():
            raise ValueError("existing run: inspect status and resume")
        if not args.workspace or not args.goals or args.iterations < 1:
            raise ValueError("provide --workspace, --goals and positive --iterations")
        info = inspect_workspace(args.workspace)
        state = {
            "data": info,
            "goals": read(args.goals),
            "proxy": {},
            "training": {},
            "iteration": 0,
            "max_iterations": args.iterations,
            "status": "proxy",
            "reason": "Waiting for baseline Proxy evaluation",
            "events": [],
        }
        if not isinstance(state["goals"], list) or not state["goals"]:
            raise ValueError("expected ordered list of goals")
    else:
        state = read(statefile)
        info = state["data"]
        if action == "status":
            print(
                json.dumps(
                    {k: state[k] for k in ("status", "iteration", "reason", "goals")},
                    indent=2,
                )
            )
            return
        if action == "report":
            render(root, state)
            return
        if action != state["status"]:
            raise ValueError(f"expected {state['status']}, got {action}")
        paths = {k: Path(v["path"]) for k, v in info["roles"].items()}
        for k, path in paths.items():
            if (
                hashlib.sha256(path.read_bytes()).hexdigest()
                != info["roles"][k]["sha256"]
            ):
                raise ValueError(f"{k} changed, start a new run")
        i = state["iteration"]
        label = f"iter{i}" if i else "baseline"
        if action in ("proxy", "benchmark"):
            if not args.predictions:
                raise ValueError(
                    "provide --predictions as JSON object of ID to exact answer"
                )
            predictions = read(args.predictions)
            records = read(paths[action])
            if not isinstance(predictions, dict) or not predictions:
                raise ValueError("empty or malformed predictions")
            if set(predictions) != {r["id"] for r in records}:
                raise ValueError(
                    "expected exactly one entry per evaluation ID; use null for invalid responses"
                )
            result = evaluate(records, predictions, info["labels"], state["goals"])
            destination = (
                root / label / "proxy" if action == "proxy" else root / "benchmark"
            )
            save(destination / "predictions.json", predictions)
            save(destination / "metrics.json", result)
            if action == "benchmark":
                state.update(
                    benchmark=result,
                    status="complete",
                    reason=state["reason"]
                    + (
                        " · Benchmark passed"
                        if result["passed"]
                        else " · Benchmark below target"
                    ),
                )
            else:
                state["proxy"][label] = result
                best = max(state["proxy"], key=lambda key: rank(state["proxy"][key]))
                state["best_label"] = best
                state["best"] = (
                    "base model"
                    if best == "baseline"
                    else state["training"][best]["checkpoint"]
                )
                if result["passed"] or i >= state["max_iterations"]:
                    state.update(
                        status="benchmark",
                        reason="Proxy passed"
                        if result["passed"]
                        else "Iteration limit reached",
                    )
                else:
                    state.update(status="mine", reason="Proxy below target")
        elif action == "mine":
            if args.limit <= 0 or not args.similarity:
                raise ValueError("provide positive --limit and --similarity")
            pool = read(paths["mining"])
            previous = root / label / "assemble/train.json"
            old = read(previous) if i else []
            used = {r["images"][0] for r in old}
            chosen = select(
                state["proxy"][label], pool, used, args.limit, read(args.similarity)
            )
            if not chosen:
                if not args.exhausted:
                    raise ValueError(
                        "no matches, verify similarity IDs before confirming --exhausted"
                    )
                state.update(status="benchmark", reason="No eligible samples")
            else:
                key = f"iter{i + 1}"
                by_path = {r["images"][0]: r for r in pool}
                new = [by_path[x["path"]] for x in chosen]
                train = root / key / "assemble/train.json"
                save(root / key / "mining/selected.json", chosen)
                save(train, old + new)
                roles = dict(paths, train=train)
                if i:
                    roles["previous_train"] = previous
                validate(
                    roles,
                    media_root=Path(info["workspace"]),
                    expected_benchmark_sha256=info["isolation"]["benchmark_sha256"],
                )
                state["training"][key] = {
                    "added": len(new),
                    "total": len(old + new),
                    "distribution": dict(
                        Counter(r["conversations"][-1]["value"] for r in new)
                    ),
                }
                state.update(
                    iteration=i + 1,
                    status="train",
                    reason="Awaiting completed LoRA checkpoint",
                )
        elif action == "train":
            if not args.checkpoint:
                raise ValueError("provide --checkpoint after the job succeeds")
            ckpt = args.checkpoint.resolve(strict=True)
            if not ckpt.is_relative_to((root / label / "train").resolve()):
                raise ValueError(
                    "checkpoint must be inside this iteration's train directory"
                )
            if not any(
                p.is_file() and p.stat().st_size
                for p in ([ckpt] if ckpt.is_file() else ckpt.rglob("*"))
            ):
                raise ValueError("empty checkpoint")
            state["training"][label]["checkpoint"] = str(ckpt)
            state.update(status="proxy", reason="Awaiting checkpoint Proxy predictions")
    msg = f"iteration={state['iteration']} committed={action} next={state['status']} {state['reason']}"
    state["events"].append(msg)
    save(statefile, state)
    log(root, msg)
    render(root, state)
    print(msg)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=["init", "status", "proxy", "mine", "train", "benchmark", "report"],
    )
    p.add_argument("--results", type=Path, required=True)
    for name in ["workspace", "goals", "predictions", "similarity", "checkpoint"]:
        p.add_argument("--" + name, type=Path)
    p.add_argument("--iterations", type=int, default=3)
    p.add_argument("--limit", type=int, default=80)
    p.add_argument("--exhausted", action="store_true")
    a = p.parse_args()
    root = a.results.expanduser().resolve()
    if a.action == "init":
        root.mkdir(exist_ok=True, parents=True)
    if not root.is_dir():
        p.error("unknown results directory")
    with (root / ".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            step(a, root)
        except (ValueError, OSError, TypeError, KeyError) as exc:
            log(root, f"ERROR action={a.action} {exc}")
            p.error(str(exc))


if __name__ == "__main__":
    main()
