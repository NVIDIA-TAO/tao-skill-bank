#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Prepare fixed-size paired crops from an unmodified DeepPCB/PCBData checkout.

Install Pillow and run with --data PATH/PCBData --workspace NEW_DIRECTORY.
Source: https://github.com/tangsanli5201/DeepPCB (08e98c4db5922613fb97176eb3d6497d48260cb1).
"""

import argparse
import hashlib
import json
import random
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from preflight import inspect_workspace

LABELS = [
    "OK",
    "NG OPEN",
    "NG SHORT",
    "NG MOUSEBITE",
    "NG SPUR",
    "NG COPPER",
    "NG PIN_HOLE",
]
PROMPT = (
    "Compare the AOI image with the golden reference. Return exactly one of "
    + ", ".join(LABELS)
    + "."
)
# name, official source list, number of independent images, target per defect
GROUPS = [
    ("seed", "trainval", 200, 40),
    ("pool", "trainval", 150, 30),
    ("proxy", "trainval", 75, 15),
    ("benchmark", "test", 75, 15),
]


def intersects(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def candidates(boxes, width, height, size, rng):
    """Exclusive upper bounds. Leave a margin around non-target defects."""
    margin = 4
    expanded = [
        (x - margin, y - margin, r + margin, b + margin) for x, y, r, b, _ in boxes
    ]

    def crop(x, y):
        return x, y, x + size, y + size

    ok = None
    for _ in range(200):
        box = crop(rng.randrange(width - size + 1), rng.randrange(height - size + 1))
        if not any(intersects(box, z) for z in expanded):
            ok = box
            break
    defects = []
    for i, (x, y, r, b, k) in enumerate(boxes):
        if not 1 <= k <= 6 or x >= r or y >= b:
            raise ValueError("unexpected annotation")
        left = max(0, r - size)
        right = min(x, width - size)
        top = max(0, b - size)
        bottom = min(y, height - size)
        if left > right or top > bottom:
            continue
        for _ in range(20):
            box = crop(rng.randint(left, right), rng.randint(top, bottom))
            if not any(j != i and intersects(box, z) for j, z in enumerate(expanded)):
                defects.append((k, box))
                break
    return ok, defects


def prepare(data, root, seed, size, groups=GROUPS):
    rng = random.Random(seed)
    (root / "annotations").mkdir(parents=True)
    (root / "images/golden/images").mkdir(parents=True)
    splits = {}
    for split in ("trainval", "test"):
        splits[split] = [
            line.split()
            for line in (data / f"{split}.txt").read_text().splitlines()
            if line.strip()
        ]
        rng.shuffle(splits[split])
    seen = set()
    hashes = set()
    manifest = []
    all_rows = {}
    for group, split, n, q in groups:
        rows = []
        options = []

        def emit(source, paths, box, k, rows=rows, group=group):
            key = f"{source}_{k}_{len(rows)}"
            aoi = f"images/{key}.png"
            golden = f"images/golden/images/{key}.png"
            with Image.open(paths[0]) as a, Image.open(paths[1]) as g:
                if a.size != g.size:
                    raise ValueError(f"unaligned shapes for {source}")
                ac = a.crop(box)
                gc = g.crop(box)
                digest = hashlib.sha256(ac.tobytes()).hexdigest()
                if digest in hashes:
                    return False
                hashes.add(digest)
                ac.save(root / aoi)
                gc.save(root / golden)
            rows.append(
                {
                    "id": key,
                    "images": [aoi, golden],
                    "conversations": [
                        {"from": "human", "value": PROMPT},
                        {"from": "gpt", "value": LABELS[k]},
                    ],
                }
            )
            manifest.append(
                {
                    "id": key,
                    "source": source,
                    "split": group,
                    "original": [str(p.relative_to(data)) for p in paths],
                    "box": box,
                    "label": LABELS[k],
                    "aoi_pixels_sha256": digest,
                }
            )
            return True

        while len(rows) < n:
            if not splits[split]:
                raise ValueError(f"{group}: insufficient independent sources")
            name, ann = splits[split].pop()
            stub = data / name
            key = stub.stem
            if key in seen:
                continue
            paths = [
                stub.with_name(key + suffix + ".jpg") for suffix in ("_test", "_temp")
            ]
            boxes = []
            for line in (data / ann).read_text().splitlines():
                if line.strip():
                    x, y, r, b, k = map(int, re.split(r"[\s,]+", line.strip()))
                    boxes.append((x, y, r + 1, b + 1, k))
            with Image.open(paths[0]) as a:
                normal, ng = candidates(boxes, *a.size, size, rng)
            if normal and emit(key, paths, normal, 0):
                seen.add(key)
                options.extend((k, key, paths, box) for k, box in ng)
        rng.shuffle(options)
        counts = Counter()
        for k, key, paths, box in options:
            if counts[k] < q and emit(key, paths, box, k):
                counts[k] += 1
        if any(counts[k] != q for k in range(1, 7)):
            raise ValueError(
                f"{group}: expected {q} per defect, got {dict(counts)}; review size or sources"
            )
        all_rows[group] = rows

    def save(path, value):
        (root / path).write_text(json.dumps(value, indent=2) + "\n")

    save("annotations/mining_pool.json", all_rows["seed"] + all_rows["pool"])
    for role in ("proxy", "benchmark"):
        save(f"annotations/{role}_kpi.json", all_rows[role])
    save("source_manifest.json", {"seed": seed, "crop_size": size, "samples": manifest})
    save("initial_ids.json", [r["id"] for r in all_rows["seed"]])
    save(
        "goals.json",
        [
            {"class": "Normal", "metric": "precision", "target": 0.98},
            {"class": "all_defects", "metric": "recall", "target": 0.90},
            {"class": "Normal", "metric": "recall", "target": 0.80},
        ],
    )
    return inspect_workspace(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--size", type=int, default=128)
    args = parser.parse_args()
    out = args.workspace.resolve()
    if out.exists():
        parser.error("choose a new workspace directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "staging"
        prepare(args.data.resolve(), stage, args.seed, args.size)
        stage.rename(out)
    print(json.dumps(inspect_workspace(out), indent=2))
