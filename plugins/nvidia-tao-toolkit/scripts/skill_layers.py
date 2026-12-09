# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Locate skills by layer in the TAO skill bank.

Every skill sits directly under ``skills/``, and ``catalog/skill-layers.json``
records the layer of each. The files that describe a whole layer sit under
``catalog/`` as well. The repository and the plugin package are the same in this.

Releases before this layout kept every skill in a layer folder,
``skills/<layer>/<skill>/``, read the layer off the path and had no such file. A
checkout of one is still read that way.

Helper scripts ask this module where a skill or a layer-level file is instead of
joining a path themselves. The membership file decides: when it exists, no layer
folder is read, also when one was left behind by an earlier checkout.
"""

from __future__ import annotations

import json
from pathlib import Path

LAYERS = ("applications", "core", "data", "models", "platform")
CATALOG_DIR = "catalog"
MEMBERSHIP_FILE = "skill-layers.json"


def membership_path(skill_bank: Path) -> Path:
    """Path of the skill-to-layer file a flat package ships."""
    return Path(skill_bank).expanduser() / CATALOG_DIR / MEMBERSHIP_FILE


def load_membership(skill_bank: Path) -> dict[str, list[str]] | None:
    """Return ``{layer: [skill, ...]}`` from the membership file, or None without one."""
    path = membership_path(skill_bank)
    if not path.is_file():
        return None
    layers = json.loads(path.read_text(encoding="utf-8")).get("layers")
    if not isinstance(layers, dict):
        raise ValueError(f"{path} is missing a layers object")
    return {str(layer): [str(name) for name in names] for layer, names in layers.items()}


def _layer_folder(skill_bank: Path, layer: str) -> Path:
    return Path(skill_bank).expanduser() / "skills" / layer


def _flat_members(skill_bank: Path, layer: str) -> list[str] | None:
    """Skills of ``layer`` by the membership file, or None when the bank has none."""
    membership = load_membership(skill_bank)
    return None if membership is None else membership.get(layer, [])


def layer_root(skill_bank: Path, layer: str) -> Path:
    """Folder that holds the skills of ``layer``: ``skills/``, or its layer folder in an earlier release."""
    if _flat_members(skill_bank, layer) is None:
        return _layer_folder(skill_bank, layer)
    return Path(skill_bank).expanduser() / "skills"


def skill_dir(skill_bank: Path, layer: str, name: str) -> Path:
    """Directory of the skill ``name`` in ``layer``; the caller checks that it exists.

    With a membership file, a name it does not list in ``layer`` gets a path
    below that file, which cannot exist, so asking for a model by an application's
    name finds nothing and a leftover layer folder is never consulted. Without
    one the answer is the layer-folder path of an earlier release.
    """
    members = _flat_members(skill_bank, layer)
    if members is None:
        return _layer_folder(skill_bank, layer) / name
    if name in members:
        return Path(skill_bank).expanduser() / "skills" / name
    return membership_path(skill_bank) / layer / name


def layer_skill_dirs(skill_bank: Path, layer: str) -> list[Path]:
    """Existing skill directories of ``layer``, sorted by name."""
    members = _flat_members(skill_bank, layer)
    if members is None:
        folder = _layer_folder(skill_bank, layer)
        if not folder.is_dir():
            return []
        return sorted(path for path in folder.iterdir() if path.is_dir())
    root = Path(skill_bank).expanduser() / "skills"
    return [root / name for name in sorted(members) if (root / name).is_dir()]


def layer_file(skill_bank: Path, layer: str, name: str) -> Path:
    """Path of a file that sits directly in a layer folder, such as a layer manifest."""
    if _flat_members(skill_bank, layer) is None:
        return _layer_folder(skill_bank, layer) / name
    return Path(skill_bank).expanduser() / CATALOG_DIR / name
