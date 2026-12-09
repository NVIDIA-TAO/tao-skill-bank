# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for shared helpers in standalone skill installs."""

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
SETUP = ROOT / "skills/tao-setup/SKILL.md"
LAUNCH = ROOT / "skills/tao-launch-workflow/SKILL.md"
PREFLIGHT = ROOT / "skills/tao-launch-workflow/references/platform-preflight.md"
CLIP_SETUP = ROOT / "skills/tao-finetune-clip/references/standalone-setup.md"
# The three documents that print the bank check, each for the skill it belongs to.
BANK_CHECKS = [
    pytest.param(SETUP, id="tao-setup"),
    pytest.param(PREFLIGHT, id="tao-launch-workflow"),
    pytest.param(CLIP_SETUP, id="tao-finetune-clip"),
]
# The signed plugin package, where this branch carries one: a bank of the same layout.
PACKAGE = ROOT / "plugins/nvidia-tao-toolkit"
# What per-skill signing adds to a skill folder in the repository and in a
# single-skill install; the plugin package leaves these out.
SIGNING_FILES = ("skill.oms.sig", "skill-card.md", "BENCHMARK.md")
# The check starts with this line and names the skill's folder with this placeholder.
FIRST_LINE = "# TAO_SKILL_BANK_PATH not set?"
PLACEHOLDER = "<this-skill-folder>"


def _bank_check(path):
    """The bank check printed in ``path``: its first line through the same-release test."""
    text = path.read_text(encoding="utf-8")
    block = re.search(
        r"```bash\n(" + re.escape(FIRST_LINE) + r".*?\nfi \|\| \{[^\n]*\})\n", text, re.S
    )
    assert block, f"{path} prints no bank check"
    return block.group(1)


def _skill_dir(path):
    """The folder of the skill that ``path`` belongs to."""
    return ROOT / "skills" / path.relative_to(ROOT / "skills").parts[0]


def _lone_copy(path, folder):
    """A copy of the skill installed on its own under ``folder``, outside any bank."""
    skill = _skill_dir(path)
    return Path(shutil.copytree(skill, folder / skill.name))


def _required(snippet):
    """The files the check looks for under the bank, read from its own loop."""
    kind, names = re.search(r"for (item|helper) in (.*); do", snippet).groups()
    prefix = "scripts/" if kind == "helper" else ""
    return [prefix + name for name in names.split()]


def _make_bank(root, path):
    """A complete bank at ``root``: every file the check looks for, and the skill itself."""
    for item in {*_required(_bank_check(path)), "versions.yaml", "catalog/skill-layers.json"}:
        target = root / item
        target.parent.mkdir(parents=True, exist_ok=True)
        target.touch()
    (root / "plugin.json").write_text('{"name": "nvidia-tao-toolkit", "version": "0.0.0"}\n')
    _lone_copy(path, root / "skills")
    return root


def _run_check(path, skill_dir, bank=None, home=None, tools=None, interpreter="bash", before=""):
    """Run the check as a reader does: the skill's folder filled in, the variable set or not.

    On success the output is the bank the check settled on. ``tools`` replaces
    PATH with one folder, to run the check where a command is missing, and
    ``before`` is put in front of the block, for the options a caller has set.
    """
    snippet = _bank_check(path)
    assert snippet.count(PLACEHOLDER) == 1, path
    script = before + snippet.replace(PLACEHOLDER, str(skill_dir)) + '\nprintf %s "$TAO_SKILL_BANK_PATH"'
    env = {**os.environ}
    env.pop("TAO_SKILL_BANK_PATH", None)
    if bank is not None:
        env["TAO_SKILL_BANK_PATH"] = str(bank)
    if home is not None:
        env["HOME"] = str(home)
    if tools is not None:
        env["PATH"] = str(tools)
    return subprocess.run([shutil.which(interpreter), "-c", script], env=env, capture_output=True, text=True)


def _tools_without(folder, missing):
    """A PATH folder with the commands the check runs, except ``missing``."""
    folder.mkdir()
    for name in ("cmp", "diff", "grep", "sed", "head", "cat"):
        if name != missing and shutil.which(name):
            (folder / name).symlink_to(shutil.which(name))
    return folder


@pytest.mark.parametrize("path", BANK_CHECKS)
def test_standalone_check_accepts_real_checkout(path, tmp_path):
    """The documented prerequisite paths must exist in the shipped bank."""
    # A skill installed on its own, with the variable naming this checkout.
    result = _run_check(path, _lone_copy(path, tmp_path), bank=ROOT)
    assert (result.returncode, result.stdout) == (0, str(ROOT)), result.stderr
    # The skill inside this checkout finds it with no variable set: two levels up.
    result = _run_check(path, _skill_dir(path))
    assert (result.returncode, result.stdout) == (0, str(ROOT)), result.stderr


@pytest.mark.parametrize("path", BANK_CHECKS)
def test_standalone_check_accepts_complete_bank(path, tmp_path):
    """Every entry point accepts a bank containing the shared helpers."""
    bank = _make_bank(tmp_path / "bank", path)
    # A skill installed on its own, with the variable naming the bank.
    result = _run_check(path, _lone_copy(path, tmp_path), bank=bank)
    assert (result.returncode, result.stdout) == (0, str(bank)), result.stderr
    # The skill inside the bank finds it with no variable set.
    result = _run_check(path, bank / "skills" / _skill_dir(path).name)
    assert (result.returncode, result.stdout) == (0, str(bank.resolve())), result.stderr


@pytest.mark.parametrize("path", BANK_CHECKS)
def test_standalone_check_rejects_incomplete_bank(path, tmp_path):
    """An individual skill copy cannot masquerade as the full bank."""
    bank = _make_bank(tmp_path / "bank", path)
    lone = _lone_copy(path, tmp_path)
    inside = bank / "skills" / lone.name
    listed = _required(_bank_check(path))
    assert "scripts/tao_job_record.py" in listed
    # Each file the check looks for is needed: without it the bank is refused.
    for item in dict.fromkeys((*listed, "versions.yaml", "catalog/skill-layers.json")):
        (bank / item).unlink()
        for result in (_run_check(path, lone, bank=bank), _run_check(path, inside, bank=bank)):
            assert result.returncode != 0 and result.stdout == "", item
            assert re.search(r"Incomplete TAO skill bank|Missing bank helper", result.stderr), item
            assert item not in listed or item in result.stderr, result.stderr
        (bank / item).touch()
    assert _run_check(path, lone, bank=bank).returncode == 0
    # The folder of the skill is not a bank, and neither is the folder it was installed into.
    for not_a_bank in (lone, lone.parent):
        result = _run_check(path, lone, bank=not_a_bank)
        assert result.returncode != 0 and result.stdout == ""
        assert re.search(r"Incomplete TAO skill bank|Missing bank helper", result.stderr)


@pytest.mark.parametrize("path", BANK_CHECKS)
def test_standalone_check_rejects_missing_checkout(path, tmp_path):
    """An unset bank path cannot silently proceed, and no folder is tried by default."""
    home = tmp_path / "home"
    # Complete banks where a default could look: a clone in the home folder and its package.
    clone = _make_bank(home / "tao-skill-bank", path)
    _make_bank(clone / "plugins" / "nvidia-tao-toolkit", path)
    lone = _lone_copy(path, home / ".agents" / "skills")
    result = _run_check(path, lone, home=home)
    assert result.returncode != 0 and result.stdout == ""
    assert "TAO_SKILL_BANK_PATH is not set" in result.stderr
    assert "Do not guess a path" in result.stderr
    # The same banks are accepted once the variable names one: only the default is gone.
    assert _run_check(path, lone, bank=clone, home=home).returncode == 0
    assert not re.search(r"\$\{?HOME\b|~/", _bank_check(path))


@pytest.mark.parametrize("path", BANK_CHECKS)
def test_standalone_check_rejects_bank_with_another_copy_of_the_skill(path, tmp_path):
    """A skill installed on its own accepts only a bank whose copy of it is the same."""
    bank = _make_bank(tmp_path / "bank", path)
    lone = _lone_copy(path, tmp_path)
    with (bank / "skills" / lone.name / "SKILL.md").open("a", encoding="utf-8") as other:
        other.write("\nA line from another release.\n")
    result = _run_check(path, lone, bank=bank)
    assert result.returncode != 0 and result.stdout == ""
    assert "is not the release this skill came from" in result.stderr


SHELLS = [shell for shell in ("bash", "sh", "zsh") if shutil.which(shell)]


@pytest.mark.parametrize("interpreter", SHELLS)
@pytest.mark.parametrize("path", BANK_CHECKS)
def test_lone_copy_and_bank_copy_may_each_hold_files_the_other_lacks(path, interpreter, tmp_path):
    """A skill installed by itself carries its signing files; a plugin folder has none.

    Only a file that both copies have, with different content, shows another release.
    """
    bank = _make_bank(tmp_path / "a bank", path)
    lone = _lone_copy(path, tmp_path / "installed alone")
    bank_copy = bank / "skills" / lone.name
    for name in SIGNING_FILES:
        # Written here, so the test does not depend on the skill being signed at the moment.
        (lone / name).write_text("only in the installed copy\n", encoding="utf-8")
        (bank_copy / name).unlink(missing_ok=True)
    shutil.rmtree(bank_copy / "config", ignore_errors=True)
    (bank_copy / "only-in-the-bank.md").write_text("not in the installed copy\n", encoding="utf-8")
    accepted = _run_check(path, lone, bank=bank, interpreter=interpreter)
    assert (accepted.returncode, accepted.stdout) == (0, str(bank)), accepted.stderr
    # Also where the caller's shell stops at the first failing command.
    strict = _run_check(path, lone, bank=bank, interpreter=interpreter, before="set -e\n")
    assert (strict.returncode, strict.stdout) == (0, str(bank)), strict.stderr

    def refused(what):
        result = _run_check(path, lone, bank=bank, interpreter=interpreter)
        assert result.returncode != 0 and result.stdout == "", what
        assert "is not the release this skill came from" in result.stderr, what

    # A shared file below the top folder with other content.
    shared = sorted(item for item in bank_copy.rglob("*")
                    if item.is_file() and item.parent != bank_copy and (lone / item.relative_to(bank_copy)).is_file())
    assert shared, "the skill has no file below its top folder"
    nested = lone / shared[0].relative_to(bank_copy)
    kept = nested.read_bytes()
    nested.write_bytes(kept + b"\nA line from another release.\n")
    refused("a changed file below the top folder")
    nested.write_bytes(kept)
    # A folder in one copy where the other has a file.
    nested.unlink()
    nested.mkdir()
    refused("a folder opposite a file")
    nested.rmdir()
    nested.write_bytes(kept)
    assert _run_check(path, lone, bank=bank, interpreter=interpreter).returncode == 0
    # The one file both copies always have.
    with (lone / "SKILL.md").open("a", encoding="utf-8") as changed:
        changed.write("\nA line from another release.\n")
    refused("a changed SKILL.md")


@pytest.mark.skipif(not PACKAGE.is_dir(), reason="this branch carries no plugin package")
@pytest.mark.parametrize("path", BANK_CHECKS)
def test_skill_installed_by_itself_accepts_the_plugin_folder_and_the_checkout(path, tmp_path):
    """Both directions: the repository copy against the package, the package copy against the root."""
    lone = _lone_copy(path, tmp_path / "from the catalog")
    assert _run_check(path, lone, bank=PACKAGE).returncode == 0
    assert _run_check(path, lone, bank=ROOT).returncode == 0
    packaged = Path(shutil.copytree(PACKAGE / "skills" / lone.name, tmp_path / "from the plugin" / lone.name))
    assert not any((packaged / name).exists() for name in SIGNING_FILES)
    assert _run_check(path, packaged, bank=ROOT).returncode == 0
    assert _run_check(path, packaged, bank=PACKAGE).returncode == 0


@pytest.mark.parametrize("path", BANK_CHECKS)
def test_lone_copy_is_refused_when_the_two_copies_cannot_be_compared(path, tmp_path):
    """No comparison is no proof: without diff, or without the skill in the bank, the check stops."""
    bank = _make_bank(tmp_path / "bank", path)
    lone = _lone_copy(path, tmp_path / "installed")
    with_all = _tools_without(tmp_path / "all", missing=None)
    assert _run_check(path, lone, bank=bank, tools=with_all).returncode == 0
    for missing in ("diff", "grep", "cmp"):
        without = _tools_without(tmp_path / f"no-{missing}", missing=missing)
        blind = _run_check(path, lone, bank=bank, tools=without)
        assert blind.returncode != 0, f"accepted without {missing}"
        assert "is not the release this skill came from" in blind.stderr

    # A folder of that name in the bank that is not the skill.
    bank_copy = bank / "skills" / lone.name
    shutil.rmtree(bank_copy)
    bank_copy.mkdir()
    (bank_copy / "only-in-the-bank.md").write_text("no SKILL.md here\n", encoding="utf-8")
    hollow = _run_check(path, lone, bank=bank)
    assert hollow.returncode != 0 and "is not the release this skill came from" in hollow.stderr

    shutil.rmtree(bank / "skills" / lone.name)
    absent = _run_check(path, lone, bank=bank)
    assert absent.returncode != 0 and "is not the release this skill came from" in absent.stderr


@pytest.mark.parametrize("interpreter", [name for name in ("bash", "zsh") if shutil.which(name)])
@pytest.mark.parametrize("path", BANK_CHECKS)
def test_a_long_listing_under_pipefail_does_not_hide_a_changed_file(path, interpreter, tmp_path):
    """The verdict reads the whole listing: more than a pipe buffer of one-sided files, with pipefail set."""
    bank = _make_bank(tmp_path / "bank", path)
    lone = _lone_copy(path, tmp_path / "installed")
    for number in range(1500):
        (lone / f"only-here-{number:04d}-{'x' * 150}").touch()
    strict = "set -o pipefail\n"
    accepted = _run_check(path, lone, bank=bank, interpreter=interpreter, before=strict)
    assert (accepted.returncode, accepted.stdout) == (0, str(bank)), accepted.stderr
    with (lone / "SKILL.md").open("a", encoding="utf-8") as changed:
        changed.write("\nA line from another release.\n")
    refused = _run_check(path, lone, bank=bank, interpreter=interpreter, before=strict)
    assert refused.returncode != 0 and refused.stdout == ""


@pytest.mark.parametrize("path", BANK_CHECKS)
def test_exported_bank_wins_over_the_bank_around_the_skill_when_it_is_the_same_release(path, tmp_path):
    """A skill inside one bank, with the variable naming another: same plugin.json or stop."""
    around = _make_bank(tmp_path / "around", path)
    named = _make_bank(tmp_path / "named", path)
    inside = around / "skills" / _skill_dir(path).name
    same = _run_check(path, inside, bank=named)
    assert (same.returncode, same.stdout) == (0, str(named))
    (named / "plugin.json").write_text('{"name": "nvidia-tao-toolkit", "version": "9.9.9"}\n')
    other = _run_check(path, inside, bank=named)
    assert other.returncode != 0 and other.stdout == ""
    assert "is not the release this skill came from" in other.stderr


@pytest.mark.parametrize("path", BANK_CHECKS)
def test_skill_folder_that_is_a_link_into_a_bank_finds_that_bank(path, tmp_path):
    """Some hosts link a skill folder into the plugin; the bank is where the link leads."""
    bank = _make_bank(tmp_path / "bank", path)
    name = _skill_dir(path).name
    link = tmp_path / "home" / ".agents" / "skills" / name
    link.parent.mkdir(parents=True)
    link.symlink_to(bank / "skills" / name, target_is_directory=True)
    result = _run_check(path, link)
    assert (result.returncode, result.stdout) == (0, str(bank.resolve()))


@pytest.mark.parametrize("path", BANK_CHECKS)
def test_standalone_check_stops_until_the_skill_folder_is_filled_in(path):
    """Run as printed the check stops, also when the variable names a good bank."""
    result = subprocess.run(
        ["bash", "-c", _bank_check(path)],
        env={**os.environ, "TAO_SKILL_BANK_PATH": str(ROOT)},
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "skill_dir is not this skill's folder" in result.stderr


def _bash_block(path, first_line):
    """The whole fenced bash block of ``path`` that starts with ``first_line``."""
    text = path.read_text(encoding="utf-8")
    return re.search(r"```bash\n(" + re.escape(first_line) + r".*?)\n```", text, re.S).group(1)


def _python3_stub(folder, importable):
    """A ``python3`` on PATH that can, or cannot, import PyYAML."""
    folder.mkdir()
    flags = "" if importable else " -I -S"   # -S: no site-packages, so no PyYAML
    stub = folder / "python3"
    stub.write_text(f'#!/bin/sh\nexec "{sys.executable}"{flags} "$@"\n')
    stub.chmod(0o755)
    probe = subprocess.run([str(stub), "-c", "import yaml"], capture_output=True)
    assert (probe.returncode == 0) == importable, probe.stderr
    return {**os.environ, "PATH": f"{folder}{os.pathsep}{os.environ['PATH']}"}


PYYAML_INSTALL = "python3 -m pip install pyyaml"


@pytest.mark.parametrize("importable", [True, False])
def test_setup_check_reports_whether_python3_can_import_pyyaml(importable, tmp_path):
    """Seven shared helpers import yaml, so setup must not call a host ready without it."""
    block = _bash_block(SETUP, FIRST_LINE)
    lines = [line for line in block.splitlines() if "python3 -c 'import yaml'" in line]
    assert len(lines) == 1, lines
    result = subprocess.run(["bash", "-c", lines[0]], env=_python3_stub(tmp_path / "bin", importable),
                            capture_output=True, text=True)
    report = result.stdout.splitlines()
    if importable:
        assert report == ["OK: PyYAML"], result
    else:
        assert len(report) == 1 and report[0].startswith("MISSING: PyYAML"), result
        assert PYYAML_INSTALL in report[0]
    setup = SETUP.read_text(encoding="utf-8")
    compatibility = re.search(r"(?m)^compatibility: (.*)$", setup).group(1)
    assert "PyYAML" in compatibility
    assert "`MISSING: PyYAML`" in setup


@pytest.mark.parametrize("importable", [True, False])
def test_preflight_bank_check_stops_when_python3_cannot_import_pyyaml(importable, tmp_path):
    """The launch preflight helper imports yaml; the check before it must say so first."""
    block = _bash_block(PREFLIGHT, FIRST_LINE)
    assert block.count("python3 -c 'import yaml'") == 1
    assert block.count(PLACEHOLDER) == 1
    block = block.replace(PLACEHOLDER, str(_skill_dir(PREFLIGHT)))
    result = subprocess.run(
        ["bash", "-c", block + "\necho REACHED"],
        env={**_python3_stub(tmp_path / "bin", importable), "TAO_SKILL_BANK_PATH": str(ROOT)},
        capture_output=True, text=True,
    )
    if importable:
        assert result.returncode == 0 and result.stdout == "REACHED\n", result
        assert result.stderr == ""
    else:
        assert result.returncode != 0 and "REACHED" not in result.stdout, result
        message = result.stderr.splitlines()
        assert len(message) == 1 and message[0].startswith("MISSING: PyYAML"), result
        assert PYYAML_INSTALL in message[0]


@pytest.mark.parametrize("path", [SETUP, LAUNCH])
def test_card_pack_route_needs_the_pi_harness_and_a_request(path):
    """Pack drivers stop without pi, so no session is told to prefer one unasked."""
    text = " ".join(path.read_text(encoding="utf-8").split())
    assert "the `pi` harness is installed" in text
    assert "the user asked for the card-pack route" in text
    assert not re.search(r"\bprefer (?:its `driver\.sh`|the pack's|the token-efficient path)", text)


def test_packaged_clip_image_resolves_from_skill_info():
    """Image lookup uses the packaged model contract, not config.json."""
    launch = LAUNCH.read_text(encoding="utf-8")
    assert "references/skill_info.yaml" in launch
    # Neither as the path was written with layer folders nor as it is written without them.
    assert not re.search(r"skills/(?:models/)?<network>/config\.json", launch)
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/resolve_tao_image.py"),
         "--skill-bank", str(ROOT), "--model", "tao-finetune-clip",
         "--action", "inference", "--format", "json"],
        capture_output=True, text=True, check=True,
    )
    metadata = yaml.safe_load((ROOT / "skills/tao-finetune-clip/references/skill_info.yaml").read_text())
    assert json.loads(result.stdout)["image"] == metadata["container_image"]


@pytest.mark.parametrize("output,code,launches", [
    ("job-123", 0, True), ("", 0, False), ("", 2, False),
])
def test_job_record_must_precede_launch(tmp_path, output, code, launches):
    """The documented submit guard stops on failure or an empty ID."""
    launch = LAUNCH.read_text(encoding="utf-8")
    start = launch.index("  if ! JOB_ID=$(")
    end = launch.index("  # <native launch", start)
    guard = re.sub(r"<[^>]+>", "value", launch[start:end])
    bank = tmp_path / "bank"
    helper = bank / "scripts/tao_job_record.py"
    helper.parent.mkdir(parents=True)
    helper.write_text(f"#!/bin/sh\nprintf '%s' '{output}'\nexit {code}\n")
    helper.chmod(0o755)
    script = f'BANK="{bank}"\n{guard}\nprintf "LAUNCHED:%s\\n" "$JOB_ID"\n'

    result = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    assert ("LAUNCHED:job-123" in result.stdout) == launches
    assert (result.returncode == 0) == launches
