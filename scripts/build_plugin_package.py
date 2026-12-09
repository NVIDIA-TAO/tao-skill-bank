#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep the plugin package, plugins/nvidia-tao-toolkit/, equal to the repository.

The repository and the package have the same layout: every skill directly under
skills/, the shared helpers under scripts/, the layer of every skill and the two
model manifests under catalog/. The package is the part of the repository that
NVIDIA's plugin verification signs as one plugin. Every file in it is a byte
copy of the file at the same path in the repository. The exceptions are its
README.md, which the repository keeps at docs/plugin-package-readme.md, and the
files that verification writes into the folder.

    python3 scripts/build_plugin_package.py --check    # fail when the two differ
    python3 scripts/build_plugin_package.py            # copy the repository's files into the package
    python3 scripts/build_plugin_package.py --force    # the same for a signed folder

What the package holds:
  * every tracked file of every skill, except what SKILL_FILES_LEFT_OUT names:
    per-skill signing files, scanner baselines, tests with their fixtures and
    per-skill evaluation configs;
  * SUPPORT_FILES: the manifests, the helper scripts and templates the skills
    call, catalog/, AGENTS.md, versions.yaml, LICENSE, the plugin-level
    evaluation suite and the README of the package.

The one exception is in SKILL_FILES_NOT_COMPARED: the per-skill evaluation
suites, which the package ships and which may differ from the repository.

Nothing is rewritten on the way. A change to a shipped file is made in the
repository and copied with this script, together with a new version in the
manifests, because the signature covers every file of the folder.

Only files tracked by git are read, so local files (env files, results,
virtualenvs) cannot end up in the package.

An existing folder is treated with care, because verification signs it. The
files that verification writes at the root of the folder (VERIFICATION_* below)
are never written or compared, and only a signature is ever removed: a file
this script does not know stops it unless --force is given, and so does a
signature when a packaged file would change; a forced copy that changes or
removes a file also removes the signature, which no longer matches. Junk the
pipeline forbids (.DS_Store, __pycache__, *.pyc, __MACOSX) is always removed
and leaves a signature alone, because no signed file changes. Whatever is
removed is listed first, and .git is never read or touched.

Exit codes: 0 the folder was written or is up to date, 1 --check found
differences, 2 the package cannot be built, read or written (the message says
why).
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from skill_layers import CATALOG_DIR, LAYERS, MEMBERSHIP_FILE

REPO_ROOT = Path(__file__).resolve().parents[1]
PLUGIN_NAME = "nvidia-tao-toolkit"
DEFAULT_OUTPUT = PurePosixPath("plugins") / PLUGIN_NAME
MEMBERSHIP_PATH = f"{CATALOG_DIR}/{MEMBERSHIP_FILE}"
MARKETPLACE = ".claude-plugin/marketplace.json"
CURSOR_MANIFEST = ".cursor-plugin/plugin.json"
# The manifests the package ships; each names the plugin and its version.
MANIFESTS = ("plugin.json", ".claude-plugin/plugin.json", ".codex-plugin/plugin.json", CURSOR_MANIFEST)
# The marketplace files of the repository, which carry the version as well. All
# six must agree on it; scripts/validate-skills.sh check 1d holds them to that too.
MARKETPLACES = (MARKETPLACE, ".cursor-plugin/marketplace.json")

# Limits of the verification pipeline for one plugin folder.
MAX_FILES = 4096
MAX_TOTAL_BYTES = 64 * 1024 * 1024
MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_DEPTH = 64
JUNK_NAMES = (".DS_Store", "__pycache__", "__MACOSX")
JUNK_SUFFIXES = (".pyc",)

# What the package carries from outside skills/, and what needs it. A path that
# ends in "/" takes every tracked file below it. Tests, docs, CI files, the
# marketplace files, hooks/, integrations/ and templates/skill-skeleton/ stay
# out: no skill reads them. scripts/install-codex-agents.sh stays out as well:
# it installs the repository root as a plugin.
SUPPORT_FILES = {
    "AGENTS.md": "agent guidance; scripts/tao_agent_identity.py adds it to a project",
    "LICENSE": "licence of everything in the package",
    "README.md": "what the plugin is and needs, for people and for plugin validators",
    "versions.yaml": "image and wheel pins that skills and scripts/resolve_*.py read",
    "plugin.json": "Agent Plugins manifest; the bank check of the setup skills reads it",
    ".claude-plugin/plugin.json": "Claude Code manifest",
    ".claude-plugin/icon.png": "icon the Claude Code manifest names",
    ".codex-plugin/plugin.json": "Codex manifest",
    CURSOR_MANIFEST: "Cursor manifest; it lists every skill",
    "assets/nvidia.png": "logo the Codex and Cursor manifests name",
    f"{CATALOG_DIR}/automl_support.json": "AutoML support of every model; scripts/list_*.py read it",
    f"{CATALOG_DIR}/schemas.manifest.json": "schema manifest of every model; scripts/list_*.py read it",
    MEMBERSHIP_PATH: "the layer of every skill; scripts/skill_layers.py reads it",
    "evals/evals.json": "plugin-level evaluation suite",
    "scripts/check_tao_launch_preflight.py": "launch preflight of the launch and platform skills",
    "scripts/list_automl_support.py": "AutoML support listing of tao-run-automl",
    "scripts/list_tao_capabilities.py": "capability listing of tao-list-capabilities",
    "scripts/list_tao_models.py": "model listing; imported by the two listings above",
    "scripts/nccl_allreduce_probe.py": "multi-node probe of the SLURM and Kubernetes skills",
    "scripts/redact_secrets.py": "secret lint every platform skill runs before a launch",
    "scripts/resolve_tao_image.py": "container image resolver of model and application skills",
    "scripts/resolve_tao_model.py": "model alias resolver; imported by resolve_tao_image.py",
    "scripts/resolve_versions_key.py": "versions.yaml key resolver of data and application skills",
    "scripts/skill_layers.py": "layer lookup the listing and resolver scripts import",
    "scripts/tao_agent_identity.py": "identity block in a project's AGENTS.md; tao-setup runs it",
    "scripts/tao_job_record.py": "job record of the four-verb launch contract",
    "scripts/tao_slurm_ssh.py": "SSH helper the launch preflight and tao-run-deft-pas import",
    "templates/k8s/": "job templates tao-run-on-kubernetes renders",
    "templates/slurm/": "sbatch templates tao-run-on-slurm renders",
}

# Support files that the repository keeps at another path, because the path they
# have in the package is taken there: path in the package -> path in the repository.
SUPPORT_FILE_SOURCES = {
    "README.md": "docs/plugin-package-readme.md",  # README.md is the repository's own
}

# Files inside a skill folder that the package leaves out, by path inside the
# skill, and why. "*" matches within one name and never crosses "/"; a leading
# "**/" matches any number of folders and a trailing "/**" everything below one.
#
# Verification evaluates, describes and signs the package as one plugin, so
# nothing that vouches for a single skill is copied. Tests and evaluation
# configs are left out because no agent needs them at run time and every file
# in the package is scanned.
SKILL_FILES_LEFT_OUT = {
    "skill.oms.sig": "signature of the single skill; the package gets one signature of its own",
    "BENCHMARK.md": "report of the per-skill evaluation; the package gets a benchmark of its own",
    "skill-card.md": "card of the single skill; the package gets a card of its own",
    "*-review-needed.md": "request for review that per-skill signing leaves beside the card",
    "config/*-baseline.yaml": "scanner baseline of per-skill signing; nothing reads it at run "
                              "time and plugin verification accepts no baseline",
    ".gitleaks.toml": "scanner allow-list of per-skill signing; same reason as the baseline",
    ".gitleaksignore": "scanner allow-list of per-skill signing; same reason as the baseline",
    "**/tests/**": "tests of the skill's own code and their fixtures; they run in the repository",
    "**/test_*.py": "unit-test module kept beside the script it tests",
    "eval*.config": "configuration of the per-skill evaluation harness; the package is evaluated "
                    "with evals/evals.json, and each skill keeps its evals/ folder",
}

# Files that a pattern in SKILL_FILES_LEFT_OUT covers and that the package keeps:
# (skill, path inside the skill) -> why.
SKILL_FILES_KEPT = {
    ("tao-run-deft-aoi-cosmos3", "tests/test_cosmos3_bare.py"):
        "the bundled validation that the Installation section of the skill tells the user to run",
}

# Files inside a skill folder that the package ships and that may differ from the
# repository, by path inside the skill, and why. The package must hold the file;
# its content is not compared, and a copy does not overwrite it.
SKILL_FILES_NOT_COMPARED = {
    "evals/evals.json": "per-skill evaluation suite. Per-skill signing evaluates a skill with it "
                        "and needs its tasks to follow the evaluator; plugin verification reads "
                        "only the plugin-level evals/evals.json. The package keeps the copy it was "
                        "verified with until its next version.",
}

# What verification and evaluation put into the folder, all of it at the folder
# root. This script never writes these names, --check ignores them, and a copy
# never removes one without saying so. The same names inside skills/<skill>/
# are per-skill signing files, which SKILL_FILES_LEFT_OUT keeps out of the
# package: there they count as files this script does not know.
#   the report, the cards, the evaluation result;
VERIFICATION_ROOT_FILES = (
    "BENCHMARK.md", "plugin-card.json", "plugin-card.md", "skill-card.md", "eval-result.json",
)
#   a request for review;
VERIFICATION_PATTERNS = ("*-review-needed.md",)
#   the signature. It lists the files of the folder, so a copy that changes one
#   makes it stale;
SIGNATURE_FILES = ("plugin.sig.oms", "plugin.oms.sig")
#   and everything below these folders: the evaluation results.
VERIFICATION_DIRS = (".eval-results/",)


class PackageError(Exception):
    """The package cannot be built or written; the message says why."""


@dataclass
class Plan:
    """What the package must hold: path in the package -> path in the repository."""

    source: Path
    files: dict[str, str] = field(default_factory=dict)
    modes: dict[str, int] = field(default_factory=dict)
    skills: list[str] = field(default_factory=list)
    left_out: dict[str, int] = field(default_factory=dict)


@dataclass
class Found:
    """How an existing folder compares with the plan."""

    differences: list[str] = field(default_factory=list)  # missing, content or mode
    unknown: list[str] = field(default_factory=list)       # files nobody is known to write
    junk: list[str] = field(default_factory=list)          # names the pipeline forbids
    added: list[str] = field(default_factory=list)         # written by verification

    @property
    def signatures(self) -> list[str]:
        return [path for path in self.added if is_signature(path)]

    @property
    def changed(self) -> bool:
        """Whether a copy would change or remove a file the signature covers."""
        return bool(self.differences or self.unknown)

    @property
    def stale(self) -> bool:
        return bool(self.changed or self.junk)


# ─────────────────────────────── the repository ───────────────────────────────
# Variables with which git points a command at another repository or index, as
# it does for hooks; with them set, "git -C <source>" would read that one instead.
GIT_REDIRECTS = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")


def _git(source: Path, *args: str) -> bytes:
    env = {name: value for name, value in os.environ.items() if name not in GIT_REDIRECTS}
    try:
        result = subprocess.run(["git", "-C", str(source), *args], capture_output=True,
                                check=False, env=env)
    except FileNotFoundError as exc:
        raise PackageError("git is required: only tracked files are packaged") from exc
    if result.returncode != 0:
        reason = result.stderr.decode(errors="replace").strip()
        raise PackageError(f"{source} is not a git checkout: {reason}")
    return result.stdout


def tracked_files(source: Path) -> dict[str, str]:
    """Path -> git mode of every tracked file in the source checkout."""
    tracked: dict[str, str] = {}
    for row in _git(source, "ls-files", "--stage", "-z").split(b"\0"):
        if not row:
            continue
        meta, path = row.split(b"\t", 1)
        mode, _sha, stage = meta.decode().split()
        if stage != "0":
            raise PackageError(f"unmerged path in the source checkout: {path.decode()}")
        tracked[path.decode()] = mode
    return tracked


def _name_regex(name: str) -> str:
    """One path component of a pattern as a regular expression; "*" stays within the name."""
    return "[^/]*".join(re.escape(piece) for piece in name.split("*"))


def pattern_regex(pattern: str) -> re.Pattern:
    """Compile a SKILL_FILES_LEFT_OUT pattern; see the comment on that table."""
    before = after = ""
    if pattern.startswith("**/"):
        before, pattern = "(?:.*/)?", pattern[3:]
    if pattern.endswith("/**"):
        after, pattern = "/.*", pattern[:-3]
    return re.compile(before + "/".join(_name_regex(name) for name in pattern.split("/")) + after)


def left_out(skill: str, path_in_skill: str) -> str | None:
    """Why a file of a skill is not packaged: the table entry that covers it, or None."""
    if (skill, path_in_skill) in SKILL_FILES_KEPT:
        return None
    for pattern in SKILL_FILES_LEFT_OUT:
        if pattern_regex(pattern).fullmatch(path_in_skill):
            return pattern
    return None


def not_compared(path: str) -> bool:
    """Whether ``path`` of the package is a skill file whose content may differ from the repository."""
    parts = path.split("/")
    return len(parts) > 2 and parts[0] == "skills" and "/".join(parts[2:]) in SKILL_FILES_NOT_COMPARED


def _load_json(source: Path, path: str, problems: list[str]) -> dict | None:
    """The JSON object in ``path``, or None with a problem added."""
    try:
        document = json.loads((source / path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        problems.append(f"{path} cannot be read as JSON: {exc}")
        return None
    if not isinstance(document, dict):
        problems.append(f"{path} must hold a JSON object")
        return None
    return document


def layer_problems(source: Path, skills: list[str]) -> list[str]:
    """Problems of catalog/skill-layers.json: every skill folder in exactly one known layer."""
    problems: list[str] = []
    document = _load_json(source, MEMBERSHIP_PATH, problems)
    if document is None:
        return problems
    layers = document.get("layers")
    if (not isinstance(layers, dict) or set(layers) != set(LAYERS)
            or not all(isinstance(names, list) and all(isinstance(name, str) for name in names)
                       for names in layers.values())):
        return [f"{MEMBERSHIP_PATH} must have a layers object with exactly these keys, each a "
                f"list of skill names: {', '.join(LAYERS)}"]
    listed = [name for layer in LAYERS for name in layers[layer]]
    for name in sorted(set(listed)):
        if listed.count(name) > 1:
            problems.append(f"{MEMBERSHIP_PATH} lists {name} more than once")
    for name in sorted(set(skills) - set(listed)):
        problems.append(f"skills/{name}/ is in no layer of {MEMBERSHIP_PATH}")
    for name in sorted(set(listed) - set(skills)):
        problems.append(f"{MEMBERSHIP_PATH} lists {name}, and there is no skills/{name}/SKILL.md")
    return problems


def manifest_problems(source: Path, skills: list[str]) -> list[str]:
    """Problems of the manifests: one name, one version, every skill listed where skills are listed."""
    problems: list[str] = []
    versions: dict[str, str] = {}
    paths = [f"./skills/{name}" for name in skills]
    for path in MANIFESTS:
        manifest = _load_json(source, path, problems)
        if manifest is None:
            continue
        if manifest.get("name") != PLUGIN_NAME:
            problems.append(f"{path}: name is {manifest.get('name')!r}, expected {PLUGIN_NAME!r}")
        versions[path] = manifest.get("version")
        if path == CURSOR_MANIFEST and manifest.get("skills") != paths:
            problems.append(f"{path}: skills must list every skill folder, sorted by name")
    for path in MARKETPLACES:
        marketplace = _load_json(source, path, problems)
        if marketplace is None:
            continue
        metadata = marketplace.get("metadata")
        versions[path] = metadata.get("version") if isinstance(metadata, dict) else None
        entries = [entry for entry in marketplace.get("plugins") or [] if isinstance(entry, dict)]
        if PLUGIN_NAME not in [entry.get("name") for entry in entries]:
            problems.append(f"{path}: no plugin named {PLUGIN_NAME!r}")
        for entry in entries:
            listed = entry.get("skills")
            if "skills" in entry and (not isinstance(listed, list)
                                      or sorted(map(str, listed)) != paths):
                problems.append(f"{path}: plugin {entry.get('name')!r} must list every skill "
                                f"folder exactly once")
    for path, version in versions.items():
        if not isinstance(version, str) or not version:
            problems.append(f"{path}: no version")
    if len({version for version in versions.values() if isinstance(version, str)}) > 1:
        problems.append("the manifests disagree on the version: "
                        + ", ".join(f"{path} {version}" for path, version in versions.items()))
    return problems


def limit_problems(plan: Plan) -> list[str]:
    """Problems against the limits of the verification pipeline."""
    problems: list[str] = []
    if len(plan.files) > MAX_FILES:
        problems.append(f"{len(plan.files)} files, the pipeline takes at most {MAX_FILES}")
    total = 0
    for path, kept_at in plan.files.items():
        size = (plan.source / kept_at).stat().st_size
        total += size
        if size > MAX_FILE_BYTES:
            problems.append(f"{path} has {size} bytes, the pipeline takes at most {MAX_FILE_BYTES}")
        if len(path.split("/")) > MAX_DEPTH:
            problems.append(f"{path} is deeper than {MAX_DEPTH} levels")
        if is_junk(path):
            problems.append(f"{path} has a name the pipeline rejects")
        if is_verification_file(path):
            problems.append(f"{path} has a name that only verification writes")
    if total > MAX_TOTAL_BYTES:
        problems.append(f"{total} bytes in all, the pipeline takes at most {MAX_TOTAL_BYTES}")
    return problems


def plan(source: Path = REPO_ROOT) -> Plan:
    """Work out what the package must hold. Raises PackageError when the repository is not ready."""
    source = Path(source).resolve()
    tracked = tracked_files(source)
    result = Plan(source=source)
    problems: list[str] = []

    def add(package_path: str, kept_at: str) -> None:
        mode = tracked[kept_at]
        target = source / kept_at
        if not target.exists() and not target.is_symlink():
            problems.append(f"{kept_at} is tracked by git and missing from the working tree")
            return
        if mode not in ("100644", "100755") or target.is_symlink() or not target.is_file():
            problems.append(f"{kept_at} is not a regular file; only regular files are packaged")
            return
        result.files[package_path] = kept_at
        result.modes[package_path] = 0o755 if mode == "100755" else 0o644

    for path in sorted(tracked):
        parts = path.split("/")
        if parts[0] != "skills":
            continue
        if len(parts) < 3:
            problems.append(f"file under skills/ that belongs to no skill: {path}")
            continue
        reason = left_out(parts[1], "/".join(parts[2:]))
        if reason:
            result.left_out[reason] = result.left_out.get(reason, 0) + 1
        else:
            add(path, path)
    result.skills = sorted(
        path.split("/")[1] for path in tracked
        if path.startswith("skills/") and path.count("/") == 2 and path.endswith("/SKILL.md")
    )
    for name in sorted({path.split("/")[1] for path in result.files if path.startswith("skills/")}
                       - set(result.skills)):
        problems.append(f"skills/{name}/ has no SKILL.md")

    for entry in SUPPORT_FILES:
        kept_at = SUPPORT_FILE_SOURCES.get(entry, entry)
        if entry.endswith("/"):
            matches = [path for path in sorted(tracked) if path.startswith(entry)]
        else:
            matches = [kept_at] if kept_at in tracked else []
        if not matches:
            problems.append(f"the source checkout has no {kept_at}")
        for path in matches:
            add(entry if path == kept_at != entry else path, path)

    problems += layer_problems(source, result.skills)
    problems += manifest_problems(source, result.skills)
    if not problems:
        problems += limit_problems(result)
    if problems:
        raise PackageError("\n".join(problems))
    result.files = dict(sorted(result.files.items()))
    return result


# ─────────────────────────────── the folder ───────────────────────────────
def is_signature(path: str) -> bool:
    """Whether ``path`` is the signature of the package: a signature file at the folder root."""
    return path in SIGNATURE_FILES


def is_verification_file(path: str) -> bool:
    """Whether verification or evaluation, not this script, puts ``path`` into the folder."""
    if path.startswith(VERIFICATION_DIRS) or is_signature(path):
        return True
    if "/" in path:
        return False
    return path in VERIFICATION_ROOT_FILES or any(
        fnmatch.fnmatchcase(path, pattern) for pattern in VERIFICATION_PATTERNS
    )


def is_junk(path: str) -> bool:
    """Whether the pipeline rejects ``path`` for its name."""
    return any(part in JUNK_NAMES or part.endswith(JUNK_SUFFIXES) for part in path.split("/"))


def read_folder(folder: Path) -> dict[str, int | None]:
    """Path -> mode of every file in an existing folder; None marks what is not a regular file.

    ``.git`` is skipped at every level.
    """
    found: dict[str, int | None] = {}
    for parent, directories, names in os.walk(folder):
        directories[:] = sorted(name for name in directories if name != ".git")
        links = [name for name in directories if (Path(parent) / name).is_symlink()]
        for name in sorted(names + links):
            if name == ".git":
                continue
            path = Path(parent) / name
            relative = path.relative_to(folder).as_posix()
            regular = path.is_file() and not path.is_symlink()
            found[relative] = (path.stat().st_mode & 0o777) if regular else None
    return found


def inspect(package: Plan, folder: Path) -> Found:
    """Compare an existing folder with the plan."""
    on_disk = read_folder(folder) if folder.is_dir() else {}
    found = Found()
    for path in sorted(set(on_disk) - set(package.files)):
        if is_verification_file(path):
            found.added.append(path)
        elif is_junk(path):
            found.junk.append(path)
        else:
            found.unknown.append(path)
    for path, kept_at in package.files.items():
        if path not in on_disk:
            found.differences.append(f"missing: {path}")
        elif on_disk[path] is None:
            found.differences.append(f"not a regular file: {path}")
        elif (not not_compared(path)
              and (folder / path).read_bytes() != (package.source / kept_at).read_bytes()):
            found.differences.append(f"content differs: {path}")
        elif bool(on_disk[path] & 0o111) != bool(package.modes[path] & 0o111):
            found.differences.append(f"mode differs: {path}")
    return found


def check(package: Plan, folder: Path) -> list[str]:
    """Every way the folder differs from the plan, one line each; empty when it is up to date."""
    found = inspect(package, folder)
    return (found.differences
            + [f"not in the repository: {path}" for path in found.unknown]
            + [f"junk: {path}" for path in found.junk])


def _guard_folder(package: Plan, folder: Path) -> None:
    """Refuse a folder this script must not write into."""
    folder = folder.resolve()
    if folder == package.source or folder in package.source.parents:
        raise PackageError(f"{folder} is the source checkout or contains it")
    if (folder / ".git").exists():
        raise PackageError(f"{folder} is the root of a git work tree")
    if folder == package.source / DEFAULT_OUTPUT:
        return  # the package's own place in the checkout, also when a manifest went missing
    if folder.is_dir() and any(not is_junk(path.name) for path in folder.iterdir()):
        try:
            name = json.loads((folder / "plugin.json").read_text(encoding="utf-8")).get("name")
        except (OSError, ValueError, AttributeError):
            name = None
        if name != PLUGIN_NAME or not (folder / MEMBERSHIP_PATH).is_file():
            raise PackageError(f"{folder} is not empty and is not a {PLUGIN_NAME} package "
                               f"(no plugin.json with that name, or no {MEMBERSHIP_PATH})")


def write(package: Plan, folder: Path, *, force: bool = False) -> list[str]:
    """Bring the folder in line with the plan. Returns what was done, one line each."""
    _guard_folder(package, folder)
    found = inspect(package, folder)
    if not found.stale:
        return []
    if found.unknown and not force:
        raise PackageError("the folder holds files this script does not know; --force removes "
                           "them:\n" + "\n".join(f"  {path}" for path in found.unknown))
    # Junk alone leaves a signature valid: it covers no file that would change.
    signatures = found.signatures if found.changed else []
    if signatures and not force:
        raise PackageError("the folder is signed and would change; --force copies anyway and "
                           "removes the signature:\n"
                           + "\n".join(f"  {path}" for path in signatures))
    done: list[str] = []
    for path in found.unknown + found.junk + signatures:
        done.append(f"removed: {path}")
    for line in done:
        print(line)
    for path in found.unknown + found.junk + signatures:
        target = folder / path
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target)
        elif target.exists() or target.is_symlink():
            target.unlink()
    for path, kept_at in package.files.items():
        target = folder / path
        source_file = package.source / kept_at
        if target.is_symlink() or (target.exists() and not target.is_file()):
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            else:
                target.unlink()
        if not target.exists() or (not not_compared(path)
                                   and target.read_bytes() != source_file.read_bytes()):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_file, target)
            done.append(f"copied: {path}")
        if (target.stat().st_mode & 0o777) != package.modes[path]:
            target.chmod(package.modes[path])
            if f"copied: {path}" not in done:
                done.append(f"mode set: {path}")
    for parent, _directories, _names in os.walk(folder, topdown=False):
        # Bottom-up, asking the disk: a folder is empty once its empty children are gone.
        if (Path(parent) != folder and ".git" not in Path(parent).parts
                and not os.listdir(parent)):
            Path(parent).rmdir()
    return done


def summary(package: Plan) -> str:
    """A few lines that say what the package holds."""
    skill_files = sum(1 for path in package.files if path.startswith("skills/"))
    lines = [
        f"{len(package.files)} files: {len(package.skills)} skills with {skill_files} files, "
        f"{len(package.files) - skill_files} support files",
    ]
    for reason, count in sorted(package.left_out.items()):
        lines.append(f"  left out of the skills: {count} x {reason}")
    return "\n".join(lines)


def _fail(headline: str, details: str) -> int:
    print(headline, file=sys.stderr)
    for line in details.splitlines():
        print(f"  {line}", file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--source", type=Path, default=REPO_ROOT,
                        help="checkout to copy from (default: this repository)")
    parser.add_argument("--output", type=Path, default=None,
                        help=f"package folder (default: {DEFAULT_OUTPUT} in the source checkout)")
    parser.add_argument("--check", action="store_true",
                        help="write nothing; exit 1 when the folder differs from the repository")
    parser.add_argument("--force", action="store_true",
                        help="copy into a signed folder or one with unknown files; removes both")
    args = parser.parse_args(argv)
    source = args.source.resolve()
    folder = args.output if args.output is not None else source / DEFAULT_OUTPUT
    try:
        package = plan(source)
    except PackageError as exc:
        return _fail("The package cannot be built:", str(exc))
    if args.check:
        try:
            differences = check(package, folder)
        except OSError as exc:
            return _fail("The package folder cannot be read:", str(exc))
        if differences:
            print(f"{folder} differs from the repository:", file=sys.stderr)
            for line in differences:
                print(f"  {line}", file=sys.stderr)
            return 1
        print(f"{folder} is up to date.")
        print(summary(package))
        return 0
    try:
        done = write(package, folder, force=args.force)
    except (PackageError, OSError) as exc:
        return _fail("The package was not written:", str(exc))
    print(f"{folder}: " + (f"{len(done)} changes." if done else "already up to date."))
    print(summary(package))
    return 0


if __name__ == "__main__":
    sys.exit(main())
