# SPDX-License-Identifier: Apache-2.0
"""Translate TAO Framework freeform output or SigLIP k-NN output for multi-class AOI."""

import argparse
from pathlib import Path

import json


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def answers(records, outputs):
    """Framework 7.2 stores annotation IDs as video_id even for image pairs."""
    expected = {r["id"] for r in records}
    if not expected or len(expected) != len(records):
        raise ValueError("empty or duplicate annotation IDs")
    result = {}
    for row in outputs:
        key = row["video_id"]
        if key in result or key not in expected:
            raise ValueError(f"duplicate or unknown evaluation ID: {key}")
        value = row["full_response"] if "full_response" in row else row["response"]
        if value is not None and not isinstance(value, str):
            raise ValueError(f"expected raw string or null at {key}")
        result[key] = value
    if expected != result.keys():
        raise ValueError(f"missing evaluation IDs: {expected - result.keys()}")
    return result


def matches(source, target, mined, paths, queries, topn, floor):
    """Recover per-query edges from the deduplicated native source hits."""
    import numpy as np

    if not 1 <= topn <= len(source) or not -1 <= floor <= 1:
        raise ValueError("invalid neighborhood size or cosine floor")

    def matrix(rows, expected):
        names = [r["filepath"] for r in rows]
        if not names or len(set(names)) != len(names) or set(names) != set(expected):
            raise ValueError("unexpected embedding paths")
        x = np.asarray([r["embedding"] for r in rows], dtype=float)
        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError("invalid embeddings")
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        if (norms == 0).any():
            raise ValueError("zero embedding")
        return names, x / norms

    names, a = matrix(source, paths)
    ids, b = matrix(target, queries)
    hits = {r["filepath"] for r in mined}
    if not hits or not hits <= set(names):
        raise ValueError("empty or foreign k-NN result")
    scores = np.clip(b @ a.T, -1, 1)
    result = {}
    for query, row in zip(ids, scores, strict=True):
        for i in np.argsort(-row, kind="stable")[:topn]:
            if names[i] in hits and row[i] >= floor:
                result.setdefault(paths[names[i]], {})[queries[query]] = float(row[i])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["answers", "matches"])
    parser.add_argument(
        "manifest", type=Path, help="annotation JSON or mining mapping JSON"
    )
    parser.add_argument(
        "native", type=Path, help="general/results.json or mining directory"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = read(args.manifest)
    if args.action == "answers":
        result = answers(data, read(args.native))
    else:
        import pyarrow.parquet as pq

        rows = [
            pq.read_table(args.native / name).to_pylist()
            for name in (
                "source_embeddings.parquet",
                "target_embeddings.parquet",
                "mined_raw.parquet",
            )
        ]
        result = matches(*rows, **data)
    save(args.output, result)


if __name__ == "__main__":
    main()
