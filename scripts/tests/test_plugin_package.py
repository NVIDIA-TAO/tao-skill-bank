# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the plugin package and for scripts/build_plugin_package.py, which keeps it equal to the repository.

The repository and plugins/nvidia-tao-toolkit/ have the same layout, and every
file of the package is a byte copy of the file at the same path in the
repository. The first tests hold the real package to that; the rest drive the
script against a small scratch checkout. The plugin-level evaluation suite has
its own tests in test_plugin_eval_suite.py.
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_plugin_package as builder  # noqa: E402
import skill_layers  # noqa: E402

# The package is built from the files git tracks, so an extracted archive cannot build it.
pytestmark = pytest.mark.skipif(not (REPO_ROOT / ".git").exists(), reason="needs a git checkout")

PACKAGE = REPO_ROOT / builder.DEFAULT_OUTPUT
# The limits of the verification pipeline for one plugin folder, written out
# here so that a wrong constant in the script does not pass.
PIPELINE_MAX_FILES = 4096
PIPELINE_MAX_TOTAL_BYTES = 67_108_864   # 64 MiB
PIPELINE_MAX_FILE_BYTES = 16_777_216    # 16 MiB
PIPELINE_MAX_DEPTH = 64
PIPELINE_JUNK = (".DS_Store", "__pycache__", "__MACOSX")
# What only verification writes into the package; nothing in the repository is its source.
VERIFICATION_FILES = {"BENCHMARK.md", "plugin-card.md", "plugin.oms.sig"}


# ─────────────────────────────── the real package ───────────────────────────────
@pytest.fixture(scope="module")
def real_plan():
    return builder.plan(REPO_ROOT)


def test_package_equals_the_repository(real_plan):
    """Every packaged file is a byte copy of the repository's file, and none is missing or extra."""
    assert builder.check(real_plan, PACKAGE) == []


def test_only_verification_files_have_no_source_in_the_repository(real_plan):
    """Also true of a folder that waits for its signature: the three files may be absent."""
    on_disk = {path.relative_to(PACKAGE).as_posix() for path in PACKAGE.rglob("*") if path.is_file()}
    assert all(builder.is_verification_file(name) for name in VERIFICATION_FILES)
    assert all(builder.is_verification_file(path) for path in on_disk - set(real_plan.files))
    assert not any(builder.is_verification_file(path) for path in real_plan.files)


def test_every_skill_is_packaged_and_sits_directly_under_skills(real_plan):
    folders = sorted(path.name for path in (REPO_ROOT / "skills").iterdir() if path.is_dir())
    assert real_plan.skills == folders
    assert all(name.startswith("tao-") for name in folders)
    assert not any((REPO_ROOT / "skills" / layer).exists() for layer in skill_layers.LAYERS)
    for name in folders:
        assert f"skills/{name}/SKILL.md" in real_plan.files


def test_package_readme_is_kept_under_docs(real_plan):
    assert real_plan.files["README.md"] == "docs/plugin-package-readme.md"
    assert all(kept_at == path for path, kept_at in real_plan.files.items() if path != "README.md")


def test_package_stays_inside_the_pipeline_limits(real_plan):
    assert (builder.MAX_FILES, builder.MAX_TOTAL_BYTES, builder.MAX_FILE_BYTES, builder.MAX_DEPTH) == (
        PIPELINE_MAX_FILES, PIPELINE_MAX_TOTAL_BYTES, PIPELINE_MAX_FILE_BYTES, PIPELINE_MAX_DEPTH)
    assert set(PIPELINE_JUNK) <= set(builder.JUNK_NAMES)
    sizes = [(REPO_ROOT / kept_at).stat().st_size for kept_at in real_plan.files.values()]
    assert len(sizes) <= PIPELINE_MAX_FILES
    assert sum(sizes) <= PIPELINE_MAX_TOTAL_BYTES
    assert max(sizes) <= PIPELINE_MAX_FILE_BYTES
    assert max(len(path.split("/")) for path in real_plan.files) <= PIPELINE_MAX_DEPTH


def test_layer_lookup_answers_from_the_flat_repository_and_from_the_package():
    manifest = "schemas.manifest.json"
    for bank in (REPO_ROOT, PACKAGE):
        names = [path.name for layer in skill_layers.LAYERS
                 for path in skill_layers.layer_skill_dirs(bank, layer)]
        assert sorted(names) == sorted(
            path.name for path in (bank / "skills").iterdir() if path.is_dir())
        model = skill_layers.layer_skill_dirs(bank, "models")[0].name
        assert skill_layers.skill_dir(bank, "models", model) == bank / "skills" / model
        assert not skill_layers.skill_dir(bank, "applications", model).exists()
        assert skill_layers.layer_root(bank, "models") == bank / "skills"
        assert skill_layers.layer_file(bank, "models", manifest) == bank / "catalog" / manifest
        assert skill_layers.layer_file(bank, "models", manifest).is_file()


def _layers_file(bank, **members):
    layers = {layer: members.get(layer, []) for layer in skill_layers.LAYERS}
    path = bank / "catalog" / "skill-layers.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": 1, "layers": layers}), encoding="utf-8")


def test_membership_file_decides_also_when_a_layer_folder_was_left_behind(tmp_path):
    """An older clone keeps skills/<layer>/ while it holds files git does not track."""
    bank = tmp_path / "bank"
    _layers_file(bank, models=["tao-m"], data=["tao-d"])
    for name in ("tao-m", "tao-d"):
        (bank / "skills" / name).mkdir(parents=True)
    leftover = bank / "skills" / "models" / "tao-old" / "scripts" / "__pycache__"
    leftover.mkdir(parents=True)
    (leftover / "x.pyc").write_bytes(b"left behind")
    assert skill_layers.layer_skill_dirs(bank, "models") == [bank / "skills" / "tao-m"]
    assert skill_layers.layer_skill_dirs(bank, "data") == [bank / "skills" / "tao-d"]
    assert skill_layers.layer_skill_dirs(bank, "core") == []
    assert skill_layers.layer_root(bank, "models") == bank / "skills"
    assert skill_layers.skill_dir(bank, "models", "tao-m") == bank / "skills" / "tao-m"
    assert not skill_layers.skill_dir(bank, "models", "tao-d").exists()
    # A name the file does not list is not looked up in the leftover folder either.
    assert (bank / "skills" / "models" / "tao-old").is_dir()
    assert not skill_layers.skill_dir(bank, "models", "tao-old").exists()
    assert skill_layers.layer_file(bank, "models", "x.json") == bank / "catalog" / "x.json"


def test_a_checkout_of_an_earlier_release_is_read_by_its_layer_folders(tmp_path):
    """No membership file: the layer is the folder, as it was before the flat layout."""
    bank = tmp_path / "earlier"
    (bank / "skills" / "models" / "tao-m").mkdir(parents=True)
    (bank / "skills" / "models" / "x.json").write_text("{}", encoding="utf-8")
    assert skill_layers.load_membership(bank) is None
    assert skill_layers.layer_skill_dirs(bank, "models") == [bank / "skills" / "models" / "tao-m"]
    assert skill_layers.layer_skill_dirs(bank, "data") == []
    assert skill_layers.layer_root(bank, "models") == bank / "skills" / "models"
    assert skill_layers.skill_dir(bank, "models", "tao-m") == bank / "skills" / "models" / "tao-m"
    assert skill_layers.layer_file(bank, "models", "x.json") == bank / "skills" / "models" / "x.json"


@pytest.mark.parametrize("script", ["list_tao_models.py", "list_automl_support.py"])
def test_listing_scripts_answer_from_the_package_as_from_the_repository(script):
    answers = []
    for bank in (REPO_ROOT, PACKAGE):
        result = subprocess.run(
            [sys.executable, "-B", str(bank / "scripts" / script), "--skill-bank", str(bank),
             "--format", "json"],
            capture_output=True, text=True, check=True,
        )
        answers.append(json.loads(result.stdout))
    assert answers[0] == answers[1]


# A path into a layer folder, by name or as the placeholder docs used for one.
LAYER_FOLDER = re.compile(
    r"(?<![\w-])skills/(?:%s|<layer>)(?![\w-])" % "|".join(skill_layers.LAYERS))
# Shipped text that names one all the same: file -> why.
LAYER_FOLDER_ALLOWED = {
    "scripts/skill_layers.py":
        "docstring that describes the layer folders of earlier releases, which the module "
        "still reads in a checkout that has no membership file",
}


def test_no_shipped_text_points_into_a_layer_folder(real_plan):
    """The repository's files are the shipped files, so a stale path would ship as it is."""
    named = {}
    for path, kept_at in real_plan.files.items():
        try:
            text = (REPO_ROOT / kept_at).read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        found = sorted(set(LAYER_FOLDER.findall(text)))
        if found:
            named[path] = found
    assert set(named) == set(LAYER_FOLDER_ALLOWED), named


def test_agent_guidance_names_only_paths_that_exist():
    text = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    paths = set(re.findall(r"`((?:skills|scripts|catalog|templates)/[\w./-]+)`", text))
    assert len(paths) >= 3, paths
    for bank in (REPO_ROOT, PACKAGE):
        assert not sorted(path for path in paths if not (bank / path).exists())


# ─────────────────────────────── what is left out ───────────────────────────────
@pytest.mark.parametrize("inside", [
    "skill.oms.sig", "BENCHMARK.md", "skill-card.md", "tao-x-review-needed.md",
    "config/skillspector-baseline.yaml", ".gitleaks.toml", ".gitleaksignore",
    "tests/test_a.py", "tests/fixtures/a.json", "scripts/tests/data/b.csv",
    "scripts/test_helper.py", "references/tests/test_c.py", "eval.config", "eval.slow-manual.config",
])
def test_signing_files_tests_and_eval_configs_are_left_out(inside):
    assert builder.left_out("tao-any", inside)


@pytest.mark.parametrize("inside", [
    "SKILL.md", "evals/evals.json", "scripts/run.py", "scripts/smoke_test.sh", "config/defaults.yaml",
    "references/BENCHMARK.md", "references/skill_info.yaml", "cards/README.md", "contests/a.py",
])
def test_everything_an_agent_reads_or_runs_is_packaged(inside):
    assert builder.left_out("tao-any", inside) is None


def test_the_one_bundled_validation_is_packaged_although_it_is_a_test():
    assert builder.left_out("tao-run-deft-aoi-cosmos3", "tests/test_cosmos3_bare.py") is None
    assert builder.left_out("tao-run-deft-aoi", "tests/test_cosmos3_bare.py")


# ─────────────────────────────── a scratch checkout ───────────────────────────────
SKILLS = ("tao-alpha", "tao-beta")
VERSION = "9.9.9"


def _write(path: Path, text: str, mode: int = 0o644) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(mode)


def _manifest(**extra) -> str:
    return json.dumps({"name": builder.PLUGIN_NAME, "version": VERSION, **extra}, indent=2) + "\n"


def _git(folder: Path, *args: str) -> None:
    env = {name: value for name, value in os.environ.items() if name not in builder.GIT_REDIRECTS}
    subprocess.run(["git", "-C", str(folder), *args], check=True, capture_output=True, env=env)


@pytest.fixture
def source(tmp_path):
    """A small checkout with two skills and every support file."""
    root = tmp_path / "source"
    for name in SKILLS:
        skill = root / "skills" / name
        _write(skill / "SKILL.md", f"---\nname: {name}\n---\n")
        _write(skill / "scripts" / "run.sh", "#!/bin/sh\necho run\n", 0o755)
        _write(skill / "evals" / "evals.json", "[]\n")
        for inside in ("skill.oms.sig", "BENCHMARK.md", "skill-card.md", "eval.config",
                       "config/skillspector-baseline.yaml", "tests/test_run.py",
                       "tests/fixtures/sample.json", "scripts/test_run.py"):
            _write(skill / inside, "left out\n")
    listed = [f"./skills/{name}" for name in SKILLS]
    for entry in builder.SUPPORT_FILES:
        kept_at = builder.SUPPORT_FILE_SOURCES.get(entry, entry)
        if entry.endswith("/"):
            _write(root / entry / "one.tmpl", f"{entry}\n")
        elif entry in builder.MANIFESTS:
            _write(root / entry, _manifest(skills=listed) if entry == builder.CURSOR_MANIFEST
                   else _manifest())
        elif entry == builder.MEMBERSHIP_PATH:
            layers = {layer: [] for layer in skill_layers.LAYERS}
            layers["core"], layers["models"] = [SKILLS[0]], [SKILLS[1]]
            _write(root / entry, json.dumps({"schema_version": 1, "layers": layers}) + "\n")
        else:
            _write(root / kept_at, f"{entry}\n")
    for path in builder.MARKETPLACES:
        entry = {"name": builder.PLUGIN_NAME, "source": "./"}
        if path == builder.MARKETPLACE:
            entry["skills"] = listed
        _write(root / path, json.dumps({"metadata": {"version": VERSION}, "plugins": [entry]}) + "\n")
    _write(root / "untracked.env", "never packaged\n")
    _git(root, "init", "-q")
    _git(root, "add", "--", "skills", "docs", *[
        builder.SUPPORT_FILE_SOURCES.get(entry, entry) for entry in builder.SUPPORT_FILES
    ], *builder.MARKETPLACES)
    # Untracked, in places whose tracked files are packaged.
    _write(root / "skills/tao-alpha/local.env", "never packaged\n")
    _write(root / "templates/k8s/local.yaml", "never packaged\n")
    return root


def _folder(root: Path) -> Path:
    return root / builder.DEFAULT_OUTPUT


def test_copy_writes_what_the_repository_holds_and_nothing_else(source):
    package = builder.plan(source)
    folder = _folder(source)
    assert builder.write(package, folder)
    assert builder.check(package, folder) == []
    written = {path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()}
    assert written == set(package.files)
    assert "skills/tao-alpha/SKILL.md" in written and "README.md" in written
    assert (folder / "README.md").read_text() == (source / "docs/plugin-package-readme.md").read_text()
    assert (folder / "skills/tao-alpha/scripts/run.sh").stat().st_mode & 0o111
    assert not (folder / "skills/tao-alpha/SKILL.md").stat().st_mode & 0o111
    for gone in ("skill.oms.sig", "BENCHMARK.md", "skill-card.md", "eval.config",
                 "config/skillspector-baseline.yaml", "tests/test_run.py",
                 "tests/fixtures/sample.json", "scripts/test_run.py"):
        assert not (folder / "skills/tao-alpha" / gone).exists()
    for untracked in ("untracked.env", "skills/tao-alpha/local.env", "templates/k8s/local.yaml"):
        assert (source / untracked).exists() and not (folder / untracked).exists()
    assert builder.write(package, folder) == []          # a second copy changes nothing


def test_check_names_every_difference_and_a_copy_repairs_them(source):
    package = builder.plan(source)
    folder = _folder(source)
    builder.write(package, folder)
    (folder / "skills/tao-alpha/SKILL.md").write_text("edited in the package\n")
    (folder / "skills/tao-beta/SKILL.md").unlink()
    (folder / "skills/tao-beta/scripts/run.sh").chmod(0o644)
    (folder / "notes.txt").write_text("unknown\n")
    _write(folder / "old/deep/deeper/note.txt", "unknown, three folders down\n")
    # What per-skill signing writes belongs to the repository's skill folder, not to the package.
    (folder / "skills/tao-alpha/skill.oms.sig").write_text("copied by mistake\n")
    (folder / "skills/tao-alpha/BENCHMARK.md").write_text("copied by mistake\n")
    (folder / ".DS_Store").write_text("junk\n")
    assert builder.check(package, folder) == [
        "content differs: skills/tao-alpha/SKILL.md",
        "missing: skills/tao-beta/SKILL.md",
        "mode differs: skills/tao-beta/scripts/run.sh",
        "not in the repository: notes.txt",
        "not in the repository: old/deep/deeper/note.txt",
        "not in the repository: skills/tao-alpha/BENCHMARK.md",
        "not in the repository: skills/tao-alpha/skill.oms.sig",
        "junk: .DS_Store",
    ]
    before = {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()}
    with pytest.raises(builder.PackageError, match="notes.txt"):
        builder.write(package, folder)
    after = {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()}
    assert after == before                                # a refused copy touches nothing
    builder.write(package, folder, force=True)
    assert builder.check(package, folder) == []
    assert not (folder / "notes.txt").exists() and not (folder / ".DS_Store").exists()
    assert not (folder / "old").exists()                  # emptied folders go, however deep


@pytest.mark.parametrize("signature", ["plugin.oms.sig", "plugin.sig.oms"])
def test_a_signed_folder_is_copied_into_only_with_force_and_loses_its_signature(source, signature):
    package = builder.plan(source)
    folder = _folder(source)
    builder.write(package, folder)
    for name in (signature, "BENCHMARK.md", "plugin-card.md"):
        (folder / name).write_text("written by verification\n")
    assert builder.check(package, folder) == []           # what verification adds is no difference
    assert builder.write(package, folder) == []           # and nothing to copy leaves it alone
    assert (folder / signature).exists()

    # Junk changes no signed file: it goes without --force and the signature stays.
    (folder / ".DS_Store").write_text("junk\n")
    _write(folder / "scripts/__pycache__/x.pyc", "junk\n")
    assert builder.write(package, folder) == ["removed: .DS_Store", "removed: scripts/__pycache__/x.pyc"]
    assert (folder / signature).exists() and not (folder / "scripts/__pycache__").exists()
    assert builder.check(package, folder) == []

    (source / "skills/tao-alpha/SKILL.md").write_text("---\nname: tao-alpha\n---\nchanged\n")
    package = builder.plan(source)
    with pytest.raises(builder.PackageError, match="signed"):
        builder.write(package, folder)
    assert "changed" not in (folder / "skills/tao-alpha/SKILL.md").read_text()
    done = builder.write(package, folder, force=True)
    assert f"removed: {signature}" in done and "copied: skills/tao-alpha/SKILL.md" in done
    assert not (folder / signature).exists()
    assert (folder / "BENCHMARK.md").exists() and (folder / "plugin-card.md").exists()
    assert builder.check(package, folder) == []


def test_copy_refuses_a_folder_that_is_not_a_package(source, tmp_path):
    package = builder.plan(source)
    with pytest.raises(builder.PackageError, match="source checkout"):
        builder.write(package, source)
    with pytest.raises(builder.PackageError, match="source checkout"):
        builder.write(package, source.parent)
    other = tmp_path / "other"
    _write(other / "data.txt", "someone else's folder\n")
    with pytest.raises(builder.PackageError, match="not empty"):
        builder.write(package, other)
    assert (other / "data.txt").exists()
    # A folder that only holds a manifest of the plugin is not the package either.
    manifest = source / ".codex-plugin" / "plugin.json"
    before = manifest.read_bytes()
    with pytest.raises(builder.PackageError, match="not empty"):
        builder.write(package, manifest.parent)
    assert manifest.read_bytes() == before and sorted(manifest.parent.iterdir()) == [manifest]
    work_tree = tmp_path / "work-tree"
    work_tree.mkdir()
    _git(work_tree, "init", "-q")
    with pytest.raises(builder.PackageError, match="git work tree"):
        builder.write(package, work_tree)


@pytest.mark.parametrize("break_it, message", [
    (lambda root: _write(root / "skills/tao-gamma/SKILL.md", "---\nname: tao-gamma\n---\n"),
     "skills/tao-gamma/ is in no layer"),
    (lambda root: _write(root / "skills/notes.md", "loose file\n"), "belongs to no skill"),
    (lambda root: _write(root / "plugin.json", _manifest().replace(VERSION, "1.0.0")),
     "disagree on the version"),
    (lambda root: _write(root / builder.CURSOR_MANIFEST, _manifest(skills=["./skills/tao-alpha"])),
     "must list every skill folder"),
    (lambda root: (root / "scripts/skill_layers.py").unlink(), "has no scripts/skill_layers.py"),
    (lambda root: _write(root / ".cursor-plugin/marketplace.json",
                         json.dumps({"metadata": {"version": "1.0.0"},
                                     "plugins": [{"name": builder.PLUGIN_NAME}]})),
     "disagree on the version"),
    (lambda root: _write(root / builder.MARKETPLACE,
                         json.dumps({"metadata": {"version": VERSION}, "plugins": []})),
     "no plugin named"),
    (lambda root: _write(root / builder.MARKETPLACE, json.dumps({
        "metadata": {"version": VERSION},
        "plugins": [{"name": builder.PLUGIN_NAME, "skills": ["./skills/tao-alpha"]}]})),
     "must list every skill folder exactly once"),
    (lambda root: _write(root / builder.MEMBERSHIP_PATH, "[]\n"), "must hold a JSON object"),
    (lambda root: _write(root / builder.MEMBERSHIP_PATH, json.dumps({"layers": dict(
        {layer: [] for layer in skill_layers.LAYERS}, core="tao-alpha", models=["tao-beta"])})),
     "each a list of skill names"),
    (lambda root: _write(root / builder.MEMBERSHIP_PATH, json.dumps({"layers": dict(
        {layer: [] for layer in skill_layers.LAYERS}, core=["tao-alpha", "tao-beta"],
        models=["tao-beta"])})), "lists tao-beta more than once"),
    (lambda root: _write(root / builder.MEMBERSHIP_PATH, json.dumps({"layers": dict(
        {layer: [] for layer in skill_layers.LAYERS}, core=["tao-alpha", "tao-gone"],
        models=["tao-beta"])})), "there is no skills/tao-gone/SKILL.md"),
])
def test_a_repository_that_is_not_ready_is_refused(source, break_it, message):
    break_it(source)
    _git(source, "add", "-A", "--", "skills", "scripts", "catalog", "plugin.json",
         ".claude-plugin", ".cursor-plugin")
    with pytest.raises(builder.PackageError, match=message):
        builder.plan(source)


def test_a_manifest_without_a_version_is_refused(source):
    for path in (*builder.MANIFESTS, *builder.MARKETPLACES):
        document = json.loads((source / path).read_text())
        document.pop("version", None)
        document.pop("metadata", None)
        (source / path).write_text(json.dumps(document))
    with pytest.raises(builder.PackageError, match="plugin.json: no version"):
        builder.plan(source)


def test_a_tracked_file_missing_from_the_working_tree_is_named(source):
    (source / "skills/tao-alpha/scripts/run.sh").unlink()
    with pytest.raises(builder.PackageError, match="run.sh is tracked by git and missing"):
        builder.plan(source)


def test_command_line_exit_codes(source, capsys):
    arguments = ["--source", str(source)]
    assert builder.main(arguments + ["--check"]) == 1                 # no folder yet
    assert builder.main(arguments) == 0
    assert builder.main(arguments + ["--check"]) == 0
    (_folder(source) / "plugin.oms.sig").write_text("signature\n")
    (source / "versions.yaml").write_text("changed: true\n")
    assert builder.main(arguments + ["--check"]) == 1
    assert "content differs: versions.yaml" in capsys.readouterr().err
    assert builder.main(arguments) == 2                               # signed and would change
    assert builder.main(arguments + ["--force"]) == 0
    assert builder.main(arguments + ["--check"]) == 0
    blocked = source.parent / "a-file"
    blocked.write_text("not a folder\n")
    assert builder.main(arguments + ["--output", str(blocked)]) == 2  # cannot be written
    elsewhere = source.parent / "elsewhere"
    assert builder.main(arguments + ["--output", str(elsewhere)]) == 0
    assert builder.main(arguments + ["--output", str(elsewhere), "--check"]) == 0
    (source / "plugin.json").write_text("not json\n")
    assert builder.main(arguments + ["--check"]) == 2


# ─────────────────────────────── more of the same, case by case ───────────────────────────────
@pytest.mark.parametrize("inside", [
    "references/x-review-needed.md", "config/sub/x-baseline.yaml", "evals/eval.config",
    "skill-card.md.j2", "scripts/tests.py",
])
def test_patterns_are_anchored_and_a_star_stays_inside_one_name(inside):
    assert builder.left_out("tao-any", inside) is None


def _layers(root, change):
    path = root / builder.MEMBERSHIP_PATH
    document = json.loads(path.read_text())
    change(document["layers"])
    path.write_text(json.dumps(document))


@pytest.mark.parametrize("break_it, message", [
    (lambda root: _layers(root, lambda layers: layers.pop("data")), "exactly these keys"),
    (lambda root: _layers(root, lambda layers: layers.update(misc=[])), "exactly these keys"),
    (lambda root: (root / builder.MEMBERSHIP_PATH).write_text("{"), "skill-layers.json cannot be read as JSON"),
    (lambda root: _write(root / ".codex-plugin/plugin.json", _manifest().replace(VERSION, "1.0.0")),
     "disagree on the version"),
    (lambda root: _write(root / ".claude-plugin/plugin.json", _manifest().replace(VERSION, "1.0.0")),
     "disagree on the version"),
    (lambda root: _write(root / builder.CURSOR_MANIFEST, _manifest(skills=[f"./skills/{name}" for name in SKILLS]).replace(VERSION, "1.0.0")),
     "disagree on the version"),
    (lambda root: _write(root / ".claude-plugin/plugin.json", _manifest().replace(builder.PLUGIN_NAME, "other")),
     "name is 'other'"),
    (lambda root: _write(root / "skills/tao-gamma/notes.md", "a folder without SKILL.md\n"),
     "skills/tao-gamma/ has no SKILL.md"),
    (lambda root: (root / "skills/tao-alpha/link.md").symlink_to("SKILL.md"), "link.md is not a regular file"),
    (lambda root: _write(root / "skills/tao-alpha/.DS_Store", "junk"), "name the pipeline rejects"),
])
def test_more_ways_a_repository_is_not_ready(source, break_it, message):
    break_it(source)
    _git(source, "add", "-f", "-A", "--", "skills")
    with pytest.raises(builder.PackageError, match=message):
        builder.plan(source)


@pytest.mark.parametrize("constant, value, message", [
    ("MAX_FILES", 3, "at most 3"), ("MAX_FILE_BYTES", 5, "at most 5"),
    ("MAX_TOTAL_BYTES", 50, "bytes in all"), ("MAX_DEPTH", 2, "deeper than 2 levels"),
])
def test_a_package_over_a_pipeline_limit_is_refused(source, monkeypatch, constant, value, message):
    monkeypatch.setattr(builder, constant, value)
    with pytest.raises(builder.PackageError, match=message):
        builder.plan(source)


def test_an_extra_executable_bit_is_a_difference_and_a_copy_clears_it(source):
    package, folder = builder.plan(source), _folder(source)
    builder.write(package, folder)
    (folder / "skills/tao-alpha/SKILL.md").chmod(0o755)
    assert builder.check(package, folder) == ["mode differs: skills/tao-alpha/SKILL.md"]
    assert builder.write(package, folder) == ["mode set: skills/tao-alpha/SKILL.md"]
    assert builder.check(package, folder) == []


def test_everything_verification_writes_is_ignored_and_a_forced_copy_removes_only_the_signature(source):
    package, folder = builder.plan(source), _folder(source)
    builder.write(package, folder)
    kept = ["BENCHMARK.md", "plugin-card.json", "plugin-card.md", "skill-card.md", "eval-result.json",
            "tao-review-needed.md", ".eval-results/run-1/eval-result.json"]
    for name in kept + ["plugin.oms.sig"]:
        _write(folder / name, "written by verification\n")
    assert builder.check(package, folder) == []
    (source / "versions.yaml").write_text("changed: true\n")
    package = builder.plan(source)
    assert builder.write(package, folder, force=True) == ["removed: plugin.oms.sig", "copied: versions.yaml"]
    assert [name for name in kept + ["plugin.oms.sig"] if (folder / name).exists()] == kept


def test_a_file_nobody_writes_costs_the_signature_as_well(source):
    package, folder = builder.plan(source), _folder(source)
    builder.write(package, folder)
    (folder / "plugin.oms.sig").write_text("signature\n")
    (folder / "notes.txt").write_text("unknown\n")
    with pytest.raises(builder.PackageError, match="notes.txt"):
        builder.write(package, folder)
    assert builder.write(package, folder, force=True) == ["removed: notes.txt", "removed: plugin.oms.sig"]


def test_junk_is_recognised_by_any_part_of_its_path(source):
    package, folder = builder.plan(source), _folder(source)
    builder.write(package, folder)
    junk = ["__MACOSX/skills/tao-alpha/._SKILL.md", "scripts/stale.pyc"]
    for name in junk:
        _write(folder / name, "junk\n")
    assert builder.check(package, folder) == [f"junk: {name}" for name in junk]
    assert builder.write(package, folder) == [f"removed: {name}" for name in junk]
    assert not (folder / "__MACOSX").exists()


def test_links_in_the_folder_are_differences_and_a_forced_copy_does_not_follow_them(source, tmp_path):
    package, folder = builder.plan(source), _folder(source)
    builder.write(package, folder)
    outside = tmp_path / "outside"
    _write(outside / "keep.txt", "outside\n")
    (folder / "linked").symlink_to(outside, target_is_directory=True)
    target = folder / "skills/tao-alpha/SKILL.md"
    target.unlink()
    target.symlink_to(outside / "keep.txt")
    assert builder.check(package, folder) == [
        "not a regular file: skills/tao-alpha/SKILL.md", "not in the repository: linked"]
    builder.write(package, folder, force=True)
    assert builder.check(package, folder) == []
    assert (outside / "keep.txt").read_text() == "outside\n" and not target.is_symlink()


def test_check_reads_a_folder_that_is_a_work_tree_without_its_git_folder(source):
    package, folder = builder.plan(source), _folder(source)
    builder.write(package, folder)
    _git(folder, "init", "-q")
    assert builder.check(package, folder) == []


def test_copy_refuses_a_foreign_folder_even_when_forced(source, tmp_path):
    package = builder.plan(source)
    layers = (source / builder.MEMBERSHIP_PATH).read_text()
    for name, manifest in (("plain", None), ("another-plugin", json.dumps({"name": "another-plugin"})),
                           ("broken", "not json"), ("no-layers", _manifest())):
        other = tmp_path / name
        _write(other / "data.txt", "someone else's folder\n")
        if manifest is not None:
            _write(other / "plugin.json", manifest)
        if name != "no-layers":
            _write(other / builder.MEMBERSHIP_PATH, layers)
        with pytest.raises(builder.PackageError, match="not empty"):
            builder.write(package, other, force=True)
        assert (other / "data.txt").exists()


def test_the_summary_says_what_the_package_holds_and_removals_are_listed(source, tmp_path, capsys):
    out = tmp_path / "elsewhere"
    arguments = ["--source", str(source), "--output", str(out)]
    assert builder.main(arguments) == 0
    assert (out / "plugin.json").is_file() and not _folder(source).exists()
    text = capsys.readouterr().out
    assert "2 skills with 6 files" in text and "left out of the skills: 4 x **/tests/**" in text
    assert builder.main(arguments + ["--check"]) == 0
    text = capsys.readouterr().out
    assert f"{out} is up to date." in text and "2 skills with 6 files" in text
    (out / "notes.txt").write_text("unknown\n")
    assert builder.main(arguments + ["--force"]) == 0
    assert "removed: notes.txt" in capsys.readouterr().out


def test_a_folder_that_cannot_be_read_ends_a_check_with_exit_code_2(source, capsys, monkeypatch):
    assert builder.main(["--source", str(source)]) == 0

    def unreadable(_folder):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(builder, "read_folder", unreadable)
    assert builder.main(["--source", str(source), "--check"]) == 2
    assert "cannot be read" in capsys.readouterr().err


def test_the_packages_own_folder_is_repaired_when_a_manifest_went_missing(source):
    package, folder = builder.plan(source), _folder(source)
    builder.write(package, folder)
    (folder / "plugin.json").unlink()
    (folder / builder.MEMBERSHIP_PATH).unlink()
    assert builder.check(package, folder) == [
        f"missing: {builder.MEMBERSHIP_PATH}", "missing: plugin.json"]
    builder.write(package, folder)
    assert builder.check(package, folder) == []


def test_a_first_copy_goes_into_a_folder_that_holds_only_junk(source, tmp_path):
    package, out = builder.plan(source), tmp_path / "new"
    _write(out / ".DS_Store", "junk\n")
    builder.write(package, out)
    assert builder.check(package, out) == [] and not (out / ".DS_Store").exists()


# ───────────────────── the commands a shipped document prints ─────────────────────
IDENTITY_SECTION = "## Optional: agent identity for Codex and Cursor"
BEGIN_MARKER = "<!-- BEGIN nvidia-tao-toolkit agent identity"
PLACEHOLDER = "<this-skill-folder>"


def _bash(script, cwd, home, bank=None):
    env = {key: value for key, value in os.environ.items() if key != "TAO_SKILL_BANK_PATH"}
    env.update(HOME=str(home), PYTHONDONTWRITEBYTECODE="1")
    if bank is not None:
        env["TAO_SKILL_BANK_PATH"] = str(bank)
    return subprocess.run(["bash", "-c", script], cwd=cwd, env=env, capture_output=True, text=True)


@pytest.mark.parametrize("bank", [REPO_ROOT, PACKAGE], ids=["repository", "package"])
def test_setup_skill_adds_and_removes_the_identity_as_its_commands_say(bank, tmp_path):
    """The bash block under the identity heading of tao-setup, run the three ways a reader runs it."""
    section = (bank / "skills/tao-setup/SKILL.md").read_text(encoding="utf-8").split(IDENTITY_SECTION, 1)[1]
    commands = re.search(r"```bash\n(.*?)```", section, re.S).group(1)
    assert commands.count(PLACEHOLDER) == 1
    home, project = tmp_path / "home", tmp_path / "project"
    home.mkdir()
    project.mkdir()

    # Not filled in and no variable exported: the block stops and writes nothing.
    unfilled = _bash(commands, project, home)
    assert unfilled.returncode == 1
    assert "Set TAO_SKILL_BANK_PATH to the plugin folder first" in unfilled.stderr
    assert list(project.iterdir()) == []

    # The reader fills in the folder of the skill: the helper is two levels above it.
    added = _bash(commands.replace(PLACEHOLDER, str(bank / "skills" / "tao-setup")), project, home)
    assert added.returncode == 0, added.stderr
    written = (project / "AGENTS.md").read_text(encoding="utf-8")
    assert written.startswith(BEGIN_MARKER)

    # An exported variable wins, and the block needs no editing then.
    hooked = _bash(commands, project, home, bank=bank)
    assert hooked.returncode == 0 and "Nothing to do" in hooked.stdout, hooked.stderr
    assert (project / "AGENTS.md").read_text(encoding="utf-8") == written

    # "remove" in place of "add", as the text after the block says.
    removal = commands.replace('"$helper" add', '"$helper" remove')
    assert removal != commands
    assert _bash(removal, project, home, bank=bank).returncode == 0
    assert list(project.iterdir()) == [] and list(home.iterdir()) == []
