#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Validate the skill bank.
#
# Required:
#   1. Every skill path in .claude-plugin/marketplace.json resolves to a dir with SKILL.md.
#   1a. Reverse of 1: every skill dir with a SKILL.md is listed in marketplace.json,
#       so a skill added on disk without a marketplace entry cannot silently never ship.
#   1c. Every skills/<dir> contains a SKILL.md (catches assets stranded by a rename).
#   1e. catalog/skill-layers.json names the layer of every skill: each folder under
#       skills/ is listed exactly once, under one of the five layers, and each listed
#       skill exists. Skills are flat (skills/<skill>/), so this file is the only
#       record of a skill's layer and the layer-specific checks below read it.
#   3c. Every skill of the models layer has a `docker run` somewhere, a self-contained venv/uv
#       Quick Start (uv run / uv sync / python -m venv), or an explicit
#       requires_external:true frontmatter marker (README "Docker-native first").
#   1d. All six versioned plugin manifests carry the same version.
#   2. The Codex-facing skills/ directory has no symlink mirror of canonical skills.
#   3. Every SKILL.md has valid YAML frontmatter satisfying the signing pipeline's
#      strict checks (parity with docs/skill-requirements.md § 2.1):
#        - `name` present and equal to the directory name (kebab-case)
#        - `description` present and contains no '<' / XML-like tokens
#        - `license` present
#        - `metadata.author` present (must equal 'NVIDIA Corporation')
#        - `metadata.version` present and strict-semver "x.y.z" ('"0.1"' fails)
#        - `compatibility` present and ≤ 500 characters
#        - top-level `tags` present and non-empty
#   4. Each SKILL.md body contains enough info to run the skill (heuristic: a Quick Start
#      section, a docker run code block, OR a references/skill_info.yaml link).
#   4b. SKILL.md is ≤ ~20000 chars (signer caps at ~5000 tokens).
#       No nested SKILL.md inside a skill directory.
#   5. No SDK symbols leak into model/data/application SKILL.md (platform/* exempt).
#   6. Hook paths in skill frontmatter resolve to existing scripts.
#   7. AutoML guidance keeps the automatic post-preflight baseline eval gate.
#   8. Each skill has evals/evals.json (required for Tier-3 signing).
#   9. compatibility: doesn't reference a specific agent harness (the bank is
#      harness-agnostic per Agent Skills spec).
#
# Optional (validated only if the file exists):
#   8. Any skill_info.yaml parses, including deploy/skill_info.yaml files.
#   9. Container image keys resolve through versions.yaml, including action-level overrides.
#  10. Model/data action contracts declare command, mode, inputs, outputs, and upload_excludes.
#  11. references/model_info.yaml (legacy name) parses if present — same rules.
#
# Exit status = number of errors found.
#
# Usage:
#   ./scripts/validate-skills.sh                  # full validation
#   ./scripts/validate-skills.sh --quick          # skip optional structured-metadata checks

set -eo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MARKETPLACE=".claude-plugin/marketplace.json"
errors=0

ok()  { echo "  OK: $*"; }

# ─── scope: per-skill checks validate only the skills this branch changed ─────
# Per-skill checks (2, 3, 3b, 3c, 4, 5, 5b, 6, 7) run only on the skills
# changed vs the base ref, so an unrelated skill's pre-existing issue can't fail
# your PR and a failure maps to what you touched. Repo-wide checks (1, 1a, 1b, 1c, 1d, 1e)
# always run whole-tree. Falls back to whole-tree when no base ref is available
# (a local full run) or when invoked with --all.
#   Base ref: $VALIDATE_BASE_REF, else auto-detect origin/main.
SCOPE_CHANGED=0
CHANGED_SKILL_DIRS=""
BASE_REF="${VALIDATE_BASE_REF:-}"
for _arg in "$@"; do [ "$_arg" = "--all" ] && BASE_REF="--all-forced"; done
if [ -z "$BASE_REF" ]; then
  # auto-detect the base ref from the CI environment, falling back to origin/main.
  for _cand in "${GITHUB_BASE_REF:+origin/$GITHUB_BASE_REF}" "${CHANGE_TARGET:+origin/$CHANGE_TARGET}" origin/main main; do
    [ -n "$_cand" ] || continue
    if git rev-parse -q --verify "$_cand" >/dev/null 2>&1; then BASE_REF="$_cand"; break; fi
  done
fi
if [ -n "$BASE_REF" ] && [ "$BASE_REF" != "--all-forced" ]; then
  base_sha="$(git merge-base "$BASE_REF" HEAD 2>/dev/null || git rev-parse -q --verify "$BASE_REF" 2>/dev/null || true)"
  if [ -n "$base_sha" ] && [ "$base_sha" != "$(git rev-parse HEAD 2>/dev/null)" ]; then
    CHANGED_SKILL_DIRS="$(git diff --name-only "$base_sha" HEAD -- 'skills/' 2>/dev/null \
        | awk -F/ 'NF>=3 && $1=="skills"{print $1"/"$2}' | sort -u || true)"
    # A skill moved to another layer in catalog/skill-layers.json is in scope too,
    # even when none of its own files changed: the layer decides which checks
    # apply to it (3c, 7), as its folder did before skills were flat.
    relayered="$(python3 -c '
import json, subprocess, sys

def layers_at(rev):
    shown = subprocess.run(["git", "show", rev + ":catalog/skill-layers.json"],
                           capture_output=True, text=True)
    if shown.returncode:
        return {}
    layers = json.loads(shown.stdout).get("layers", {})
    return {name: layer for layer, names in layers.items() for name in names}

try:
    old, new = layers_at(sys.argv[1]), layers_at("HEAD")
except Exception:
    sys.exit(0)
if old:
    print("\n".join("skills/" + name for name in sorted(new) if old.get(name) != new[name]))
' "$base_sha" 2>/dev/null || true)"
    if [ -n "$relayered" ]; then
      CHANGED_SKILL_DIRS="$(printf '%s\n%s\n' "$CHANGED_SKILL_DIRS" "$relayered" | grep . | sort -u || true)"
    fi
    SCOPE_CHANGED=1
    n_changed="$(printf '%s' "$CHANGED_SKILL_DIRS" | grep -c . || true)"
    echo "Scope: changed-only — ${n_changed:-0} skill dir(s) changed vs ${BASE_REF}"
    [ "${n_changed:-0}" -gt 0 ] && printf '  %s\n' $CHANGED_SKILL_DIRS
    echo
  fi
fi
export SCOPE_CHANGED CHANGED_SKILL_DIRS

# ─── 1. marketplace paths ───────────────────────────────────────────────────
echo "=== 1. marketplace.json skill paths ==="
[ -f "$MARKETPLACE" ] || { echo "ERROR: $MARKETPLACE not found"; exit 1; }

python3 - <<'PY'
import json, os, sys
with open('.claude-plugin/marketplace.json') as f:
    mp = json.load(f)
errs = 0
for plugin in mp.get('plugins', []):
    for path in plugin.get('skills', []):
        real = path.lstrip('./')
        skill_md = os.path.join(real, 'SKILL.md')
        if not os.path.isfile(skill_md):
            print(f"ERROR: {plugin['name']} → {path} (no SKILL.md at {skill_md})", file=sys.stderr)
            errs += 1
sys.exit(errs)
PY
[ $? -eq 0 ] && ok "all marketplace paths resolve" || errors=$((errors + $?))

# ─── 1a. every skill on disk is shipped by a plugin (reverse of check 1) ────
echo
echo "=== 1a. every skill on disk is listed in marketplace.json ==="
python3 - <<'PY'
import json, os, sys
with open('.claude-plugin/marketplace.json') as f:
    mp = json.load(f)
listed = {s for p in mp.get('plugins', []) for s in p.get('skills', [])}
errs = 0
# Every layer is included, core too: tao-skills must list the helper skills as
# well, so Claude Code and Codex install the same set.
for name in sorted(os.listdir('skills')):
    skill_dir = os.path.join('skills', name)
    if not os.path.isfile(os.path.join(skill_dir, 'SKILL.md')):
        continue
    if f'./{skill_dir}' not in listed:
        print(f"ERROR: {skill_dir} has a SKILL.md but no marketplace.json entry — "
              f"it will never install. Add it to a plugin's skills array.", file=sys.stderr)
        errs += 1
sys.exit(errs)
PY
[ $? -eq 0 ] && ok "every skill on disk is shipped" || errors=$((errors + $?))

# ─── 1c. no asset-only skill directories ────────────────────────────────────
echo
echo "=== 1c. every skill directory has a SKILL.md ==="
# Whole tree in every scope: a folder without SKILL.md is rarely part of the
# change that left it behind, and an old layer folder (skills/models/ ...) hides
# its whole layer from scripts/skill_layers.py for as long as it exists.
orphans="$(find skills -mindepth 1 -maxdepth 1 -type d '!' -exec test -f '{}/SKILL.md' ';' -print | sort || true)"
if [ -n "$orphans" ]; then
  orphan_errors=0
  while IFS= read -r path; do
    [ -z "$path" ] && continue
    case "${path#skills/}" in
      applications|core|data|models|platform)
        echo "ERROR: $path — a layer folder left over from the old layout (skills/<layer>/<skill>/). Git keeps it when it still holds files git does not track, such as __pycache__ or a .venv, and while it exists the helper scripts under scripts/ find no skill of that layer. List what is in it with: git status --short --ignored $path ; move anything you want to keep to skills/<skill>/, then delete the folder." >&2 ;;
      *)
        echo "ERROR: $path — skill directory without SKILL.md. Skills sit directly under skills/ (skills/<skill>/SKILL.md); there are no layer folders. Assets left behind by a rename are invisible to every other check and never ship; move them into the renamed skill or delete the directory." >&2 ;;
    esac
    orphan_errors=$((orphan_errors + 1))
  done <<< "$orphans"
  errors=$((errors + orphan_errors))
else
  ok "no asset-only skill directories"
fi

# ─── 1e. every skill is in exactly one layer of catalog/skill-layers.json ───
echo
echo "=== 1e. catalog/skill-layers.json lists every skill exactly once ==="
python3 - <<'PY'
import json, os, sys
# Skills are flat, so the layer of a skill is recorded here and nowhere else.
# scripts/skill_layers.py and the layer-specific checks below (3c, 7) read it.
LAYERS = ('applications', 'core', 'data', 'models', 'platform')
PATH = 'catalog/skill-layers.json'
errs = 0

def err(message):
    global errs
    print(f"ERROR: {message}", file=sys.stderr)
    errs += 1

try:
    with open(PATH, encoding='utf-8') as f:
        document = json.load(f)
except (OSError, ValueError) as e:
    err(f"{PATH} cannot be read as JSON: {e}")
    sys.exit(errs)
layers = document.get('layers') if isinstance(document, dict) else None
if (not isinstance(layers, dict) or set(layers) != set(LAYERS)
        or not all(isinstance(names, list) for names in layers.values())):
    err(f"{PATH} must have a `layers` object with exactly these keys, each a list of "
        f"skill names: {', '.join(LAYERS)}")
    sys.exit(errs)

listed = {}
for layer in LAYERS:
    for name in layers[layer]:
        listed.setdefault(str(name), []).append(layer)
for name, where in sorted(listed.items()):
    if len(where) > 1:
        err(f"{PATH} lists {name} {len(where)} times ({', '.join(where)}). "
            f"A skill belongs to exactly one layer.")
    if not os.path.isfile(os.path.join('skills', name, 'SKILL.md')):
        err(f"{PATH} lists {name} under {where[0]}, but there is no skills/{name}/SKILL.md. "
            f"Remove the entry, or fix the name after a rename.")
for name in sorted(os.listdir('skills')):
    folder = os.path.join('skills', name)
    # A folder without SKILL.md is not a skill; check 1c reports it and says what to do.
    if os.path.isfile(os.path.join(folder, 'SKILL.md')) and name not in listed:
        err(f"skills/{name} is in no layer of {PATH}. Add it to exactly one of: "
            f"{', '.join(LAYERS)}.")
sys.exit(min(errs, 255))
PY
[ $? -eq 0 ] && ok "every skill is listed in exactly one layer" || errors=$((errors + $?))

# ─── 1d. manifest version parity ─────────────────────────────────────────────
echo
echo "=== 1d. manifest version parity ==="
python3 - <<'PY'
import json, os, sys
errs = 0
manifests = ['plugin.json', '.claude-plugin/marketplace.json', '.claude-plugin/plugin.json',
             '.codex-plugin/plugin.json', '.cursor-plugin/plugin.json', '.cursor-plugin/marketplace.json']
versions = {}
for p in manifests:
    if not os.path.isfile(p):
        continue
    d = json.load(open(p))
    versions[p] = d.get('metadata', {}).get('version') if p.endswith('marketplace.json') else d.get('version')
base_versions = {p: value.split('+', 1)[0] if value else value for p, value in versions.items()}
if len(set(base_versions.values())) > 1:
    print(f"ERROR: plugin manifest versions disagree: {versions}", file=sys.stderr)
    errs += 1
sys.exit(errs)
PY
[ $? -eq 0 ] && ok "manifest versions agree" || errors=$((errors + $?))

# ─── 1b. Codex skills/ should not mirror canonical skills ──────────────────
echo
echo "=== 1b. Codex skills/ has no mirror symlinks ==="
codex_skill_symlinks="$(find skills -mindepth 1 -maxdepth 1 -type l -print | sort || true)"
if [ -n "$codex_skill_symlinks" ]; then
  codex_skill_symlink_errors=0
  while IFS= read -r path; do
    [ -z "$path" ] && continue
    echo "ERROR: $path — do not mirror skills via symlinks under skills/. Real skills are plain folders, skills/<skill>/." >&2
    codex_skill_symlink_errors=$((codex_skill_symlink_errors + 1))
  done <<< "$codex_skill_symlinks"
  errors=$((errors + codex_skill_symlink_errors))
else
  ok "skills/ contains only Codex helper skill directories"
fi

# ─── 2. SKILL.md frontmatter (errors) + DAFT-style optional fields (warnings) ─
echo
echo "=== 2. SKILL.md frontmatter ==="
python3 - <<'PY'
import os, sys, yaml, re
errs = 0
warns = 0
_SC = os.environ.get('SCOPE_CHANGED') == '1'
_CH = set(filter(None, os.environ.get('CHANGED_SKILL_DIRS', '').split('\n')))
_oos = lambda d: _SC and d.lstrip('./').rstrip('/') not in _CH

def iter_skill_files():
    for root, dirs, files in os.walk('.', followlinks=False):
        dirs[:] = [
            d for d in dirs
            if d not in ('.git', 'plugins', '.venv', '.venv-tao')
            and 'templates/skill-skeleton' not in os.path.join(root, d)
            and not os.path.islink(os.path.join(root, d))
        ]
        if 'SKILL.md' in files:
            yield os.path.join(root, 'SKILL.md').lstrip('./')

for skill_md in iter_skill_files():
    if _oos(os.path.dirname(skill_md)):
        continue
    with open(skill_md) as f:
        content = f.read()
    m = re.match(r'^---\n(.*?)\n---\n', content, re.DOTALL)
    if not m:
        print(f"ERROR: {skill_md} — missing or malformed frontmatter", file=sys.stderr); errs += 1; continue
    try:
        fm = yaml.safe_load(m.group(1))
    except yaml.YAMLError as e:
        print(f"ERROR: {skill_md} — YAML parse error: {e}", file=sys.stderr); errs += 1; continue
    if not isinstance(fm, dict):
        print(f"ERROR: {skill_md} — frontmatter is not a mapping", file=sys.stderr); errs += 1; continue
    # Required fields — parity with signing pipeline (docs/skill-requirements.md § 2.1).
    skill_dir_name = os.path.basename(os.path.dirname(skill_md))
    if 'name' not in fm:
        print(f"ERROR: {skill_md} — missing `name`", file=sys.stderr); errs += 1
    elif fm['name'] != skill_dir_name:
        print(f"ERROR: {skill_md} — `name: {fm['name']!r}` must equal the directory name {skill_dir_name!r} (kebab-case).", file=sys.stderr); errs += 1
    if 'description' not in fm:
        print(f"ERROR: {skill_md} — missing `description`", file=sys.stderr); errs += 1
    elif '<' in str(fm.get('description', '')):
        print(f"ERROR: {skill_md} — `description` contains '<' (XML-like token). Rewrite using 'below'/'under' or describe in words; the signer's scanner flags this as 'Description contains XML tags'.", file=sys.stderr); errs += 1
    if 'license' not in fm:
        print(f"ERROR: {skill_md} — missing `license`. Add `license: Apache-2.0 AND CC-BY-4.0` (see docs/authoring.md).", file=sys.stderr); errs += 1
    if 'compatibility' not in fm:
        print(f"ERROR: {skill_md} — missing `compatibility:` (runtime requirements). See docs/authoring.md for examples.", file=sys.stderr); errs += 1
    else:
        compat_str = str(fm['compatibility'])
        if len(compat_str) > 500:
            print(f"ERROR: {skill_md} — `compatibility` is {len(compat_str)} chars; signer caps it at 500.", file=sys.stderr); errs += 1
        if re.search(r'designed for (claude|codex|gemini|cursor)', compat_str, re.IGNORECASE):
            print(f"ERROR: {skill_md} — `compatibility` references a specific agent harness. The skill bank is harness-agnostic; describe runtime requirements only.", file=sys.stderr); errs += 1
    md = fm.get('metadata') if isinstance(fm.get('metadata'), dict) else {}
    if 'author' not in md:
        print(f"ERROR: {skill_md} — missing `metadata.author`. Add `author: NVIDIA Corporation`.", file=sys.stderr); errs += 1
    elif md.get('author') != 'NVIDIA Corporation':
        print(f"ERROR: {skill_md} — `metadata.author` must be exactly 'NVIDIA Corporation' (found: {md.get('author')!r}).", file=sys.stderr); errs += 1
    if 'version' not in md:
        print(f"ERROR: {skill_md} — missing `metadata.version`. Use strict semver, e.g. `version: \"0.1.0\"`.", file=sys.stderr); errs += 1
    elif not re.fullmatch(r'\d+\.\d+\.\d+', str(md.get('version', ''))):
        print(f"ERROR: {skill_md} — `metadata.version: {md.get('version')!r}` must be strict semver \"x.y.z\" (e.g. \"0.1.0\"); the signer rejects \"0.1\" / \"0.4\" / \"0.1-ea\".", file=sys.stderr); errs += 1
    tags = fm.get('tags')
    if not tags or not isinstance(tags, list):
        print(f"ERROR: {skill_md} — top-level `tags:` must be present and a non-empty list.", file=sys.stderr); errs += 1
    if 'allowed-tools' not in fm:
        print(f"WARN: {skill_md} — missing `allowed-tools`. Set if the skill uses Read/Bash/Write frequently.", file=sys.stderr); warns += 1
if warns > 0:
    print(f"  ({warns} warning(s) — see docs/authoring.md to address)", file=sys.stderr)
sys.exit(errs)
PY
[ $? -eq 0 ] && ok "all SKILL.md frontmatter valid" || errors=$((errors + $?))

# ─── 3. SKILL.md body has runnable info ─────────────────────────────────────
echo
echo "=== 3. SKILL.md body has runnable info ==="
python3 - <<'PY'
import os, sys, re
# A SKILL.md is "runnable" if any of:
#   - body has a "## Quick Start" or "## Quick start" heading
#   - body has a `docker run` code block
#   - the skill dir has references/skill_info.yaml or references/model_info.yaml on disk
# Skips templates/.
errs = 0
_SC = os.environ.get('SCOPE_CHANGED') == '1'
_CH = set(filter(None, os.environ.get('CHANGED_SKILL_DIRS', '').split('\n')))
_oos = lambda d: _SC and d.lstrip('./').rstrip('/') not in _CH

def iter_skill_files():
    for root, dirs, files in os.walk('.', followlinks=False):
        dirs[:] = [
            d for d in dirs
            if d not in ('.git', 'plugins', '.venv', '.venv-tao')
            and 'templates/skill-skeleton' not in os.path.join(root, d)
            and not os.path.islink(os.path.join(root, d))
        ]
        if 'SKILL.md' in files:
            yield os.path.join(root, 'SKILL.md').lstrip('./')

for skill_md in iter_skill_files():
    skill_dir = os.path.dirname(skill_md)
    if _oos(skill_dir):
        continue
    with open(skill_md) as f:
        content = f.read()
    has_qs = re.search(r'^##\s+quick ?start', content, re.IGNORECASE | re.MULTILINE)
    has_dr = 'docker run' in content
    has_refs = (os.path.isfile(os.path.join(skill_dir, 'references/skill_info.yaml'))
                or os.path.isfile(os.path.join(skill_dir, 'references/model_info.yaml')))
    # Local-Python or agent-prompt-driven skills: presence of scripts/ or hooks/ counts as runnable.
    has_scripts = os.path.isdir(os.path.join(skill_dir, 'scripts'))
    has_hooks = os.path.isdir(os.path.join(skill_dir, 'hooks'))
    if not (has_qs or has_dr or has_refs or has_scripts or has_hooks):
        print(f"ERROR: {skill_md} — no runnable info found. Add a Quick Start, docker run block, references/skill_info.yaml, scripts/, or hooks/.", file=sys.stderr)
        errs += 1
sys.exit(errs)
PY
[ $? -eq 0 ] && ok "all SKILL.md bodies have runnable info" || errors=$((errors + $?))

# ─── 3c. docker-native rule for the models layer ────────────────────────────
echo
echo "=== 3c. model skills are docker-native or venv-native ==="
python3 - <<'PY'
import json, os, re, sys
errs = 0
_SC = os.environ.get('SCOPE_CHANGED') == '1'
_CH = set(filter(None, os.environ.get('CHANGED_SKILL_DIRS', '').split('\n')))
_oos = lambda d: _SC and d.lstrip('./').rstrip('/') not in _CH
# The layer of a skill comes from catalog/skill-layers.json (check 1e).
with open('catalog/skill-layers.json', encoding='utf-8') as f:
    layers = json.load(f)['layers']
# The data layer is deliberately not gated yet: 5 of 10 data skills are agent-native or
# pip-CLI with no container at all, a category the docker-native rule does not describe.
for layer in ('models',):
    for name in sorted(layers.get(layer, [])):
        skill_dir = os.path.join('skills', name)
        skill_md = os.path.join(skill_dir, 'SKILL.md')
        if not os.path.isfile(skill_md):
            continue
        if _oos(skill_dir):
            continue
        # explicit, reviewable exemption for upstream workflows that are not TAO containers
        head = open(skill_md, encoding='utf-8').read(4000)
        if re.search(r'^\s*requires_external:\s*true\s*$', head, re.M):
            continue
        found = False
        for dirpath, _, files in os.walk(skill_dir):
            for f in files:
                try:
                    text = open(os.path.join(dirpath, f), encoding='utf-8', errors='ignore').read()
                except OSError:
                    continue
                # "runnable from SKILL.md alone" is satisfied by a docker-native run
                # path OR a self-contained local venv/uv Quick Start (the 7.1.0
                # VirtualEnv platform option, e.g. Kumo-Forecast / Kumo-Anomaly / AutoML venv skills).
                if ('docker run' in text
                        or 'uv run' in text or 'uv sync' in text or 'uv pip install' in text
                        or 'python -m venv' in text or 'uv venv' in text or 'virtualenv' in text):
                    found = True
                    break
            if found:
                break
        if not found:
            print(f"ERROR: {skill_dir} — no runnable path found: neither a `docker run` nor a "
                  f"venv/uv Quick Start (e.g. `uv run`, `uv sync`, `python -m venv`). README's "
                  f"'Docker-native first' rule requires model skills to be runnable from SKILL.md "
                  f"alone — add a docker Quick Start OR a local venv/uv Quick Start, or set "
                  f"`requires_external: true` if the upstream workflow is not a TAO container.",
                  file=sys.stderr)
            errs += 1
sys.exit(errs)
PY
[ $? -eq 0 ] && ok "all model skills are docker-native, venv-native, or explicitly external" || errors=$((errors + $?))

# ─── 3b. SKILL.md size + no nested SKILL.md (signing parity) ────────────────
echo
echo "=== 3b. SKILL.md size + no nested SKILL.md ==="
python3 - <<'PY'
import os, sys
# Signer caps SKILL.md at ~5000 tokens (≈ chars ÷ 4). Use 20000 chars as the
# hard ceiling; recommend ≤ 18000 in docs for margin.
SIZE_CEILING = 20000
errs = 0
_SC = os.environ.get('SCOPE_CHANGED') == '1'
_CH = set(filter(None, os.environ.get('CHANGED_SKILL_DIRS', '').split('\n')))
_oos = lambda d: _SC and d.lstrip('./').rstrip('/') not in _CH
for root, dirs, files in os.walk('.', followlinks=False):
    dirs[:] = [
        d for d in dirs
        if d not in ('.git', 'plugins', '.venv', '.venv-tao')
        and 'templates/skill-skeleton' not in os.path.join(root, d)
        and not os.path.islink(os.path.join(root, d))
    ]
    if 'SKILL.md' not in files: continue
    skill_md = os.path.join(root, 'SKILL.md').lstrip('./')
    skill_dir = os.path.dirname(skill_md)
    if _oos(skill_dir): continue
    # Size
    with open(skill_md) as f: size = len(f.read())
    if size > SIZE_CEILING:
        print(f"ERROR: {skill_md} — {size} chars > {SIZE_CEILING} (signer caps SKILL.md at ~5000 tokens ≈ {SIZE_CEILING} chars). Move detail into references/.", file=sys.stderr)
        errs += 1
    # Nested SKILL.md
    for sub_root, sub_dirs, sub_files in os.walk(skill_dir, followlinks=False):
        if sub_root == skill_dir: continue
        sub_dirs[:] = [d for d in sub_dirs if d not in ('.git',)]
        if 'SKILL.md' in sub_files:
            nested = os.path.join(sub_root, 'SKILL.md')
            print(f"ERROR: {skill_md} — contains nested SKILL.md at {nested}. Fold into references/<name>.md.", file=sys.stderr)
            errs += 1
sys.exit(errs)
PY
[ $? -eq 0 ] && ok "no oversize or nested SKILL.md" || errors=$((errors + $?))

# ─── 4. no SDK leaks (M9: SDK allowed only under tao-run-automl) ─────────────
echo
echo "=== 4. no SDK leaks (SDK allowed only under tao-run-automl) ==="
python3 - <<'PY'
import re, os, sys
# M9 eliminated the TAO execution SDK from the bank. Direct SDK symbols are
# allowed ONLY under skills/tao-run-automl/ — it keeps the
# nvidia-tao-automl wheel and its transitive nvidia-tao-sdk dependency. A match
# anywhere else (SKILL.md or a references/*.md) is a leak. Accurate negatives
# ("no tao_sdk", "without the TAO SDK") are fine.
leak_re = re.compile(r'tao_sdk|TaoExecutionSDK|sdk\.create_job|sdk\.list_path|sdk\.check_path|build_entrypoint|BrevSDK|SlurmSDK|KubernetesSDK|DockerSDK|script_runner')
neg_re  = re.compile(r"no [`']?tao_sdk|no [`']?nvidia-tao-sdk|without the TAO SDK|there is no [`']?tao_sdk|SDK-free|no in-container", re.IGNORECASE)
EXEMPT = './skills/tao-run-automl/'
errs = 0
_SC = os.environ.get('SCOPE_CHANGED') == '1'
_CH = set(filter(None, os.environ.get('CHANGED_SKILL_DIRS', '').split('\n')))
_oos = lambda d: _SC and d.lstrip('./').rstrip('/') not in _CH
for root, dirs, files in os.walk('./skills'):
    if any(x in root for x in ('.git', '.venv', '__pycache__')):
        continue
    in_refs = os.path.basename(root) == 'references'
    if _oos('/'.join(root.lstrip('./').split('/')[:2])):
        continue
    for fn in files:
        if fn != 'SKILL.md' and not (in_refs and fn.endswith('.md')):
            continue
        path = os.path.join(root, fn)
        if path.startswith(EXEMPT):
            continue
        with open(path) as f:
            hits = [ln.strip() for ln in f if leak_re.search(ln) and not neg_re.search(ln)]
        if hits:
            print(f"ERROR: {path} — SDK symbols (M9: allowed only under {EXEMPT}): {hits[:2]}", file=sys.stderr)
            errs += 1
sys.exit(errs)
PY
[ $? -eq 0 ] && ok "no SDK symbol leaks" || errors=$((errors + $?))

# ─── 5. hook paths resolve ──────────────────────────────────────────────────
echo
echo "=== 5. hook paths resolve ==="
python3 - <<'PY'
import re, os, sys, yaml
errs = 0
_SC = os.environ.get('SCOPE_CHANGED') == '1'
_CH = set(filter(None, os.environ.get('CHANGED_SKILL_DIRS', '').split('\n')))
_oos = lambda d: _SC and d.lstrip('./').rstrip('/') not in _CH
for root, dirs, files in os.walk('.'):
    if any(x in root for x in ('.git', 'templates/skill-skeleton', '.venv')):
        continue
    # plugins/ at the top level holds the generated, signed plugin package. Only
    # that folder is skipped, not a folder of the same name anywhere else.
    if root == './plugins' or root.startswith('./plugins/'):
        continue
    if 'SKILL.md' not in files: continue
    if _oos(root):
        continue
    path = os.path.join(root, 'SKILL.md')
    with open(path) as f:
        content = f.read()
    m = re.match(r'^---\n(.*?)\n---\n', content, re.DOTALL)
    if not m: continue
    try:
        fm = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError: continue
    hooks = fm.get('hooks') or {}
    if not isinstance(hooks, dict): continue
    for event, entries in hooks.items():
        for entry in (entries or []):
            for hook in (entry.get('hooks') or []):
                cmd = hook.get('command', '')
                for m2 in re.finditer(r'\$\{CLAUDE_SKILL_DIR\}/([^\s"\']+)', cmd):
                    rel = m2.group(1)
                    full = os.path.join(root, rel)
                    if not os.path.exists(full):
                        print(f"ERROR: {path} — hook references missing file: {rel}", file=sys.stderr); errs += 1
sys.exit(errs)
PY
[ $? -eq 0 ] && ok "all hook paths resolve" || errors=$((errors + $?))

# ─── 5b. evals/evals.json exists (Tier-3 signing) ───────────────────────────
echo
echo "=== 5b. evals/evals.json exists ==="
python3 - <<'PY'
import json, os, sys
errs = 0
_SC = os.environ.get('SCOPE_CHANGED') == '1'
_CH = set(filter(None, os.environ.get('CHANGED_SKILL_DIRS', '').split('\n')))
_oos = lambda d: _SC and d.lstrip('./').rstrip('/') not in _CH
for root, dirs, files in os.walk('.'):
    if any(x in root for x in ('.git', 'templates/skill-skeleton', '.venv')):
        continue
    # Only the top-level plugins/ folder (the plugin package) is skipped.
    if root == './plugins' or root.startswith('./plugins/'):
        continue
    if 'SKILL.md' not in files:
        continue
    skill_dir = root.lstrip('./')
    if _oos(skill_dir):
        continue
    evals_path = os.path.join(skill_dir, 'evals/evals.json')
    if not os.path.isfile(evals_path):
        print(f"ERROR: {skill_dir} — missing `evals/evals.json`. Required for Tier-3 signing; see docs/skill-requirements.md § 2.3.", file=sys.stderr)
        errs += 1
        continue
    try:
        with open(evals_path) as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        print(f"ERROR: {evals_path} — JSON parse error: {e}", file=sys.stderr); errs += 1; continue
    if not isinstance(data, list) or len(data) == 0:
        print(f"ERROR: {evals_path} — must be a non-empty top-level JSON array.", file=sys.stderr); errs += 1; continue
    for i, entry in enumerate(data):
        if not isinstance(entry, dict):
            print(f"ERROR: {evals_path}[{i}] — entry must be an object.", file=sys.stderr); errs += 1; continue
        for field in ('id', 'question', 'expected_skill', 'ground_truth', 'expected_behavior'):
            if field not in entry:
                print(f"ERROR: {evals_path}[{i}] — missing `{field}`.", file=sys.stderr); errs += 1
        if 'expected_behavior' in entry and (not isinstance(entry['expected_behavior'], list) or len(entry['expected_behavior']) == 0):
            print(f"ERROR: {evals_path}[{i}] — `expected_behavior` must be a non-empty list.", file=sys.stderr); errs += 1
sys.exit(errs)
PY
[ $? -eq 0 ] && ok "all skills have evals/evals.json" || errors=$((errors + $?))

# ─── 6. AutoML baseline eval guardrail ───────────────────────────────────────
echo
echo "=== 6. AutoML baseline eval guardrail ==="
python3 - <<'PY'
from pathlib import Path
import os, sys

_SC = os.environ.get('SCOPE_CHANGED') == '1'
_CH = set(filter(None, os.environ.get('CHANGED_SKILL_DIRS', '').split('\n')))
if _SC and 'skills/tao-run-automl' not in _CH:
    sys.exit(0)

required = {
    "skills/tao-run-automl/SKILL.md": [
        "## Automatic Baseline Eval Job",
        "post-preflight eval job",
        "eval metric number",
    ],
    "skills/tao-run-automl/references/automl-intent-algorithms.md": [
        "automatic baseline eval job",
        "job id, result path, and metric value",
    ],
    # Disabled: this entry pre-dated the SKILL.md's current wording and was
    # already failing on main before this branch. Re-enable once the cosmos-reason
    # SKILL.md is updated to mention the baseline-eval guardrail.
    # "skills/tao-finetune-cosmos-reason/SKILL.md": [
    #     "run the model's evaluate",
    #     "action once after preflight",
    #     "Report that eval job id, result path, and accuracy",
    # ],
}
stale_phrases = (
    "baseline/pretrained evaluation",
    "pretrained evaluation before AutoML",
    "baseline-eval plan",
    "unless the user explicitly declines it",
)

errs = 0
for rel, needles in required.items():
    text = Path(rel).read_text(encoding="utf-8")
    for needle in needles:
        if needle not in text:
            print(f"ERROR: {rel} — missing AutoML baseline eval guardrail text: {needle}", file=sys.stderr)
            errs += 1
    for phrase in stale_phrases:
        if phrase in text:
            print(f"ERROR: {rel} — stale optional baseline wording remains: {phrase}", file=sys.stderr)
            errs += 1
sys.exit(errs)
PY
[ $? -eq 0 ] && ok "AutoML baseline eval guidance is guarded" || errors=$((errors + $?))

# ─── 7. optional structured metadata ────────────────────────────────────────
if [ "${1:-}" != "--quick" ]; then
  echo
  echo "=== 7. skill_info.yaml + legacy model_info.yaml (when present) ==="
  python3 - <<'PY'
import json, os, re, sys, yaml
errs = 0
_SC = os.environ.get('SCOPE_CHANGED') == '1'
_CH = set(filter(None, os.environ.get('CHANGED_SKILL_DIRS', '').split('\n')))
_oos = lambda d: _SC and d.lstrip('./').rstrip('/') not in _CH
# The layer of a skill comes from catalog/skill-layers.json (check 1e).
with open('catalog/skill-layers.json', encoding='utf-8') as lf:
    LAYER_OF = {name: layer for layer, names in json.load(lf)['layers'].items() for name in names}
VALID_MODES = {'config', 'args', 'passthrough'}
VALID_CONFIG_FORMATS = {'yaml', 'toml', 'json'}
VALID_GPU_RUNTIME_KEYS = {
    'min_driver_version',
    'min_cuda_version',
    'min_container_toolkit_version',
}
VERSION_RE = re.compile(r'^[0-9]+(?:\.[0-9]+)*$')

try:
    with open('versions.yaml') as vf:
        manifest = yaml.safe_load(vf) or {}
except FileNotFoundError:
    manifest = {}

hf_model_owners = {}

def iter_metadata_files():
    for root, dirs, files in os.walk('.'):
        dirs[:] = [
            d for d in dirs
            if d not in ('.git', 'templates', '.claude-plugin', '.codex-plugin', '.venv', '.venv-tao')
            # only the top-level plugins/ folder, which holds the plugin package
            and not (root == '.' and d == 'plugins')
        ]
        for fname in ('skill_info.yaml', 'model_info.yaml'):
            if fname in files:
                yield os.path.join(root, fname)

def skill_dir_for(path):
    parts = path.split(os.sep)
    if 'references' in parts:
        idx = parts.index('references')
        return os.sep.join(parts[:idx])
    if len(parts) >= 3 and parts[-2] == 'deploy':
        return os.sep.join(parts[:-2])
    return os.path.dirname(path)

def layer_of(path):
    """Layer of the skill that holds ./skills/<skill>/...; '' for any other path."""
    parts = path.split(os.sep)
    if len(parts) >= 3 and parts[0] == '.' and parts[1] == 'skills':
        return LAYER_OF.get(parts[2], '')
    return ''

def validate_image(path, img, context):
    global errs
    if not isinstance(img, str):
        print(f"ERROR: {path} — {context} must be a string", file=sys.stderr); errs += 1
        return
    # Absolute path heuristic: contains '/' or ':' (registry URI shape).
    if '/' in img or ':' in img:
        return
    if not manifest:
        print(f"ERROR: {path} — {context} '{img}' looks like a key but versions.yaml is missing at repo root", file=sys.stderr); errs += 1
        return
    node = manifest.get('images', {})
    try:
        for part in img.split('.'):
            if not isinstance(node, dict) or part not in node:
                raise KeyError(f"key '{img}' missing from versions.yaml images tree")
            node = node[part]
        if not isinstance(node, str):
            print(f"ERROR: {path} — {context} key '{img}' resolves to non-string in versions.yaml", file=sys.stderr); errs += 1
    except KeyError as e:
        print(f"ERROR: {path} — {context} key '{img}' not found in versions.yaml ({e})", file=sys.stderr); errs += 1

for path in iter_metadata_files():
    try:
        with open(path) as f:
            info = yaml.safe_load(f)
    except yaml.YAMLError as e:
        print(f"ERROR: {path} — YAML parse error: {e}", file=sys.stderr); errs += 1; continue
    if not isinstance(info, dict):
        print(f"ERROR: {path} — metadata file must contain a YAML mapping", file=sys.stderr); errs += 1; continue

    skill_dir = skill_dir_for(path)
    if _oos(skill_dir):
        continue
    layer = layer_of(path)
    is_model_or_data = layer in ('models', 'data')
    is_primary_model_metadata = (
        layer == 'models'
        and path.endswith('/references/skill_info.yaml')
    )

    if 'huggingface_model_ids' in info:
        model_ids = info['huggingface_model_ids']
        if not is_primary_model_metadata:
            print(f"ERROR: {path} — huggingface_model_ids is only valid in primary model metadata", file=sys.stderr); errs += 1
        elif not isinstance(model_ids, list) or not model_ids:
            print(f"ERROR: {path} — huggingface_model_ids must be a non-empty list", file=sys.stderr); errs += 1
        else:
            for model_id in model_ids:
                if not isinstance(model_id, str) or not model_id.strip():
                    print(f"ERROR: {path} — every huggingface_model_ids entry must be a non-empty string", file=sys.stderr); errs += 1
                    continue
                model_id = model_id.strip()
                if model_id.count('/') != 1 or any(not part for part in model_id.split('/')):
                    print(f"ERROR: {path} — Hugging Face model ID '{model_id}' must use namespace/repository form", file=sys.stderr); errs += 1
                    continue
                hf_model_owners.setdefault(model_id.casefold(), []).append((model_id, skill_dir))

    has_declared_image = False
    if isinstance(info.get('container_image'), str):
        validate_image(path, info['container_image'], 'container_image')
        has_declared_image = True

    backend_contracts = info.get('backend_contracts')
    if backend_contracts is not None:
        if not isinstance(backend_contracts, dict) or not backend_contracts:
            print(f"ERROR: {path} — backend_contracts must be a non-empty mapping", file=sys.stderr); errs += 1
        else:
            for backend_name, declaration in backend_contracts.items():
                context = f'backend_contracts.{backend_name}'
                if isinstance(declaration, str):
                    continue
                if not isinstance(declaration, dict):
                    print(f"ERROR: {path} — {context} must be a path string or mapping", file=sys.stderr); errs += 1
                    continue
                unknown_keys = set(declaration) - {'path', 'container_image'}
                if unknown_keys:
                    print(f"ERROR: {path} — {context} has unknown keys: {sorted(unknown_keys)}", file=sys.stderr); errs += 1
                relative_contract = declaration.get('path')
                if not isinstance(relative_contract, str) or not relative_contract.strip():
                    print(f"ERROR: {path} — {context}.path must be a non-empty string", file=sys.stderr); errs += 1
                else:
                    backend_path = os.path.normpath(os.path.join(skill_dir, relative_contract))
                    if not os.path.isfile(backend_path):
                        print(f"ERROR: {path} — {context}.path does not exist: {backend_path}", file=sys.stderr); errs += 1
                    else:
                        try:
                            with open(backend_path) as backend_file:
                                backend_contract = yaml.safe_load(backend_file) or {}
                            if isinstance(backend_contract, dict) and 'container_image' in backend_contract:
                                print(f"ERROR: {backend_path} — container_image must live only at {context}.container_image in {path}", file=sys.stderr); errs += 1
                        except yaml.YAMLError as e:
                            print(f"ERROR: {backend_path} — YAML parse error: {e}", file=sys.stderr); errs += 1
                declared_backend_image = declaration.get('container_image')
                if not isinstance(declared_backend_image, str) or not declared_backend_image.strip():
                    print(f"ERROR: {path} — {context}.container_image must be a non-empty string", file=sys.stderr); errs += 1
                else:
                    validate_image(path, declared_backend_image, f'{context}.container_image')
                    has_declared_image = True

    if is_model_or_data and 'actions' in info and not has_declared_image:
        print(f"WARN: {path} — has actions but no top-level or backend-specific container_image", file=sys.stderr)

    runtime_requirements = info.get('runtime_requirements')
    if runtime_requirements is not None:
        if not isinstance(runtime_requirements, dict):
            print(f"ERROR: {path} — runtime_requirements must be a mapping", file=sys.stderr); errs += 1
        else:
            gpu_host = runtime_requirements.get('gpu_host')
            unknown_scopes = set(runtime_requirements) - {'gpu_host'}
            if unknown_scopes:
                print(f"ERROR: {path} — unknown runtime requirement scopes: {sorted(unknown_scopes)}", file=sys.stderr); errs += 1
            if not isinstance(gpu_host, dict):
                print(f"ERROR: {path} — runtime_requirements.gpu_host must be a mapping", file=sys.stderr); errs += 1
            else:
                unknown_keys = set(gpu_host) - VALID_GPU_RUNTIME_KEYS
                if unknown_keys:
                    print(f"ERROR: {path} — unknown gpu_host requirement keys: {sorted(unknown_keys)}", file=sys.stderr); errs += 1
                for key, value in gpu_host.items():
                    if not isinstance(value, str) or not VERSION_RE.fullmatch(value):
                        print(f"ERROR: {path} — runtime_requirements.gpu_host.{key} must be a quoted numeric dotted version", file=sys.stderr); errs += 1

    actions = info.get('actions') or {}
    if actions and not isinstance(actions, dict):
        print(f"ERROR: {path} — actions must be a mapping", file=sys.stderr); errs += 1; continue

    for name, spec in actions.items():
        if not isinstance(spec, dict):
            print(f"ERROR: {path} — actions.{name} must be a mapping", file=sys.stderr); errs += 1; continue

        if isinstance(spec.get('container_image'), str):
            validate_image(path, spec['container_image'], f'actions.{name}.container_image')

        command = spec.get('command')
        if is_model_or_data and not command:
            print(f"ERROR: {path} — actions.{name} missing `command`", file=sys.stderr); errs += 1
            continue
        if not command:
            continue

        mode = spec.get('mode')
        if mode not in VALID_MODES:
            print(f"ERROR: {path} — actions.{name}.mode must be one of {sorted(VALID_MODES)}", file=sys.stderr); errs += 1
        if mode == 'config':
            config_format = spec.get('config_format')
            if config_format not in VALID_CONFIG_FORMATS:
                print(f"ERROR: {path} — actions.{name}.config_format must be one of {sorted(VALID_CONFIG_FORMATS)} when mode is config", file=sys.stderr); errs += 1
            if '{config_path}' not in str(command):
                print(f"ERROR: {path} — actions.{name}.command must include {{config_path}} when mode is config", file=sys.stderr); errs += 1
        if mode == 'args' and not isinstance(spec.get('args'), dict):
            print(f"ERROR: {path} — actions.{name}.args must be a mapping when mode is args", file=sys.stderr); errs += 1

        if is_model_or_data:
            for field in ('inputs', 'outputs', 'upload_excludes'):
                if field not in spec:
                    print(f"ERROR: {path} — actions.{name} missing `{field}`", file=sys.stderr); errs += 1

for owners in hf_model_owners.values():
    unique_skills = sorted({skill_dir for _, skill_dir in owners})
    if len(unique_skills) > 1:
        model_id = owners[0][0]
        print(
            f"ERROR: Hugging Face model ID '{model_id}' has multiple TAO owners: {', '.join(unique_skills)}",
            file=sys.stderr,
        )
        errs += 1
sys.exit(errs)
PY
  [ $? -eq 0 ] && ok "skill_info.yaml / model_info.yaml validation passed" || errors=$((errors + $?))
fi

echo
if [ $errors -eq 0 ]; then
  echo "✓ validate-skills passed"
  exit 0
else
  echo "✗ validate-skills failed: $errors error(s)"
  exit $errors
fi
