#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check the role contracts and freeze a user-defined vocabulary."""

import argparse
import hashlib
import json
from pathlib import Path

from check_annotations import ROLE_CONTRACT, check
from validate_sharegpt import load_records, resolve_image
from validate_split_contract import validate


def read_classes(path):
    cfg = json.loads(path.read_text())
    labels = cfg.get("labels") if isinstance(cfg, dict) else None
    if (
        not isinstance(labels, list)
        or len(labels) < 2
        or any(
            not isinstance(x, str)
            or not x
            or not x.isprintable()
            or x != x.strip()
            or x in {"INVALID", "all_defects"}
            for x in labels
        )
        or len(set(labels)) != len(labels)
        or cfg.get("reference_class") not in labels
    ):
        raise ValueError(
            "Provide unique exact labels and one reference_class from that list"
        )
    return {"labels": labels, "reference_class": cfg["reference_class"]}


def inspect_workspace(root, *, paths=None, classes=None, media_root=None):
    root = Path(root).expanduser().resolve(strict=True)
    media_root = media_root or root
    paths = paths or {
        key: root / "annotations" / spec["filename"]
        for key, spec in ROLE_CONTRACT.items()
    }
    cfg = read_classes(classes or root / "classes.json")
    report, errors = check(paths, media_root=media_root, require_files=True)
    if errors:
        raise ValueError("\n".join(errors))
    isolation = validate(paths, media_root=media_root)
    seen, warnings = {}, []
    for role, info in report.items():
        extra = set(info["labels"]) - set(cfg["labels"])
        missing = set(cfg["labels"]) - set(info["labels"])
        if extra:
            raise ValueError(f"{role}: undeclared labels {sorted(extra)}")
        if missing:
            warnings.append(f"{role}: missing {sorted(missing)}")
        info["sha256"] = hashlib.sha256(paths[role].read_bytes()).hexdigest()
        for row in load_records(paths[role]):
            aoi, gold = (resolve_image(x, media_root) for x in row["images"])
            if aoi == gold:
                raise ValueError(f"{role}: identical input and reference path")
            key = hashlib.sha256(aoi.read_bytes()).digest()
            if seen.setdefault(key, role) != role:
                raise ValueError(f"AOI content leakage between {seen[key]} and {role}")
    return dict(
        cfg, roles=report, isolation=isolation, warnings=warnings, workspace=str(root)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--classes", type=Path)
    args = p.parse_args()
    try:
        print(
            json.dumps(
                inspect_workspace(args.workspace, classes=args.classes), indent=2
            )
        )
    except (ValueError, OSError) as exc:
        p.error(str(exc))
