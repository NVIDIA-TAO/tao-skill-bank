#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Read-only multi-class preflight using the Cosmos3 application contracts."""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.append(
    str(Path(__file__).resolve().parents[2] / "tao-run-deft-aoi-cosmos3" / "scripts")
)
import check_annotations
import validate_sharegpt
import validate_split_contract

LABEL = re.compile(r"OK|NG [A-Z][A-Z0-9_-]*")


def inspect_workspace(root):
    root = Path(root).expanduser().resolve(strict=True)
    paths = {
        role: root / "annotations" / spec["filename"]
        for role, spec in check_annotations.ROLE_CONTRACT.items()
    }
    labels = set()
    seen = {}
    for role, path in paths.items():
        for i, row in enumerate(validate_sharegpt.load_records(path)):
            turns = row.get("conversations")
            here = f"{path}[{i}]"
            if (
                not isinstance(turns, list)
                or not turns
                or not isinstance(turns[-1], dict)
            ):
                raise ValueError(f"{here}: expected a final assistant label")
            last = turns[-1]
            if (
                len(turns) != 2
                or not isinstance(turns[0], dict)
                or turns[0].get("from") != "human"
                or not isinstance(turns[0].get("value"), str)
                or last.get("from") != "gpt"
                or "value" not in last
            ):
                raise ValueError(f"{here}: use human and gpt turns with from/value")
            label = last.get("value", last.get("content"))
            if (
                last.get("from", last.get("role")) not in {"gpt", "assistant"}
                or not isinstance(label, str)
                or not LABEL.fullmatch(label)
            ):
                raise ValueError(
                    f"{here}: use OK or NG <UPPERCASE_CODE>, got {label!r}"
                )
            labels.add(label)
            if row.get("id") in (".", ".."):
                raise ValueError(f"{here}: unsafe id")
    # Scope the typed vocabulary to this check. The original binary CLI stays unchanged.
    original = validate_sharegpt.VALID_LABELS
    try:
        validate_sharegpt.VALID_LABELS = labels
        report, errors = check_annotations.check(
            paths, media_root=root, require_files=True
        )
    finally:
        validate_sharegpt.VALID_LABELS = original
    if errors:
        raise ValueError("\n".join(errors))
    isolation = validate_split_contract.validate(paths, media_root=root)
    warnings = []
    for role, info in report.items():
        info["mode"] = "typed_okng"
        missing = sorted(labels - set(info["labels"]))
        if missing:
            warnings.append(f"{role} has no samples for {missing}")
        info["sha256"] = hashlib.sha256(paths[role].read_bytes()).hexdigest()
        for i, row in enumerate(validate_sharegpt.load_records(paths[role])):
            aoi, gold = [
                validate_sharegpt.resolve_image(x, root) for x in row["images"]
            ]
            if aoi == gold:
                raise ValueError(f"{role}[{i}]: AOI and Golden paths are identical")
            digest = hashlib.sha256(aoi.read_bytes()).hexdigest()
            if digest in seen and seen[digest][0] != role:
                raise ValueError(
                    f"AOI content leakage: {seen[digest]} and {(role, str(aoi))}"
                )
            seen[digest] = (role, str(aoi))
    if "OK" not in labels or len(labels) < 2:
        raise ValueError(
            "expected OK and at least one defect type across the workspace"
        )
    return {
        "workspace": str(root),
        "labels": sorted(labels),
        "roles": report,
        "isolation": isolation,
        "warnings": warnings,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(
            json.dumps(inspect_workspace(args.workspace), indent=2, ensure_ascii=False)
        )
    except (OSError, ValueError, TypeError) as exc:
        parser.exit(2, f"preflight failed: {exc}\n")
