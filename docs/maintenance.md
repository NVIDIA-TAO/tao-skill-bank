# Maintenance — bumping container images

## Contents

- Bumping a container image
  - Verify the bump
  - Commit + PR
- Bumping the AutoML wheel
- Adding a new image
- When to use absolute paths instead of keys
- Plugin manifests
- Plugin package for verification
- Bumping the documented release pin
- Related: Python wheel install matrix


All TAO container image tags **and** Python wheel pins live in **one file**: [`versions.yaml`](../versions.yaml) at the repo root. Version bumps and upgrades are a one-line edit there for both.

Container images live under `images:`, Python wheels under `wheels:`. Skills carry the resolved value as a **stamped literal** annotated with its dotted key (`# versions-key: images.<key>` / `# versions-key: wheels.<key>`); `scripts/stamp_versions.py` fans a `versions.yaml` edit out to every stamped pin and `stamp_versions.py --check` verifies nothing is stale in CI. See "Bumping the AutoML wheel" below.

## Bumping a container image

Example: bumping the TAO Toolkit PyTorch image from `6.26.3` to `6.27.0`.

```diff
# versions.yaml
images:
  tao_toolkit:
-   pyt:        nvcr.io/nvidia/tao/tao-toolkit:6.26.3-pyt
+   pyt:        nvcr.io/nvidia/tao/tao-toolkit:6.27.0-pyt
    deploy:     nvcr.io/nvidia/tao/tao-toolkit:6.26.3-deploy
```

That's it. Every skill referencing `tao_toolkit.pyt` (28 of them today) automatically picks up the new tag at runtime.

For a multi-backend model such as Cosmos Reason, update its backend key in
`versions.yaml`, then run `scripts/stamp_versions.py`. The stamped runtime value
lives at `backend_contracts.<backend>.container_image` in the model skill's
`references/skill_info.yaml`; the referenced backend contract must not duplicate
the image field.

### Verify the bump

```bash
./scripts/validate-skills.sh                        # confirms all image key references still resolve
./scripts/resolve_tao_image.py --model tao-train-visual-changenet --action train   # expect the new tag
```

### Commit + PR

```bash
python3 scripts/stamp_versions.py          # fan the bump out to every stamped skill pin
python3 scripts/stamp_versions.py --check  # verify nothing is stale
git add versions.yaml skills
git commit -m "Bump tao_toolkit.pyt to 6.27.0-pyt"
git push -u origin <your-branch>
```

CI runs `validate-skills.sh` automatically. Merge once green.

## Bumping the AutoML wheel

`nvidia-tao-automl` is the only wheel the bank installs directly — `tao-run-automl`
uses it for hyperparameter search. It is on public PyPI and pinned in the
`wheels:` section of `versions.yaml`. Bumping is a one-line edit per entry —
symmetric with images:

```diff
# versions.yaml
wheels:
-   tao_automl_brev:     nvidia-tao-automl[brev]==7.0.0
+   tao_automl_brev:     nvidia-tao-automl[brev]==7.1.0
```

Skill Preflights carry the pin as a stamped literal (annotated `# versions-key: wheels.<key>`), so after re-stamping the new pin propagates automatically — no per-skill grep, no hardcoded URLs.

The AutoML wheel pulls `nvidia-tao-sdk` transitively; the `wheels.tao_sdk_*`
entries are retained only to document that transitive dependency (the bank no
longer installs the SDK directly) — they are not a user install path.

## Adding a new image

1. Add an entry to `versions.yaml` under the appropriate group:

   ```yaml
   images:
     tao_toolkit:
       my_new_image: nvcr.io/nvidia/tao/tao-toolkit:6.26.3-my-new-image
   ```

2. In the skill's `references/skill_info.yaml`, reference by key:

   ```yaml
   container_image: tao_toolkit.my_new_image
   ```

3. Run the validator — confirms the key resolves.

## When to use absolute paths instead of keys

Both `container_image: tao_toolkit.pyt` (key) and `container_image: nvcr.io/.../tao-toolkit:6.26.3-pyt` (absolute) are valid indefinitely. Use absolute paths when:

- The image is **experimental** and not worth promoting to the manifest.
- The image is **third-party** (non-NVIDIA registry).
- The image is used by **only one skill** and unlikely to need a coordinated bump.

Promote to a key (`versions.yaml` entry) when:

- The image is shared by **two or more skills**.
- The image will be **bumped on a release cadence**.
- You want to track it in changelogs / release notes.

## Plugin manifests

The repository root is one plugin, `nvidia-tao-toolkit`, packaged for three harnesses.
The root `plugin.json` and the three host `plugin.json` manifests carry the same
name, version, description, license, and keywords; the marketplaces carry the
same plugin name and, where they have one, the same version:

| File | Read by | Carries skill paths |
|---|---|---|
| [`plugin.json`](../plugin.json) | Codex, the bank check of `tao-setup` | No: it declares the Agent Plugins schema, under which skills are `skills/<skill>/` |
| [`.claude-plugin/plugin.json`](../.claude-plugin/plugin.json) | Claude Code, NVIDIA's plugin evaluation | No, on purpose |
| [`.claude-plugin/marketplace.json`](../.claude-plugin/marketplace.json) | Claude Code | Yes: `nvidia-tao-toolkit` and the `tao-skills` alias |
| [`.codex-plugin/plugin.json`](../.codex-plugin/plugin.json) | Codex | One root, `./skills/` |
| [`.agents/plugins/marketplace.json`](../.agents/plugins/marketplace.json) | Codex | No |
| [`.cursor-plugin/plugin.json`](../.cursor-plugin/plugin.json) | Cursor | Yes: every skill directory |
| [`.cursor-plugin/marketplace.json`](../.cursor-plugin/marketplace.json) | Cursor | No |

Rules that are easy to break and that
`scripts/tests/test_release_install_contract.py` enforces:

- **Bump the version on every release that changes shipped content.** The
  version is Claude Code's install cache key. With an unchanged version,
  `claude plugin update` reports "already at the latest version" and delivers
  nothing. It is the plugin's own version, not the TAO release number, and all
  six versioned files must agree; `scripts/validate-skills.sh` check 1d compares
  them: the root `plugin.json` and the five host files.
- **No `skills` key in `.claude-plugin/plugin.json`.** Claude Code scans
  `skills/` one level deep, which is where every skill sits, so the manifest
  needs no list. NVIDIA's plugin evaluation accepts only the plugin's own
  `./skills` there and rejects anything else as an unsupported custom skill
  selector. The skill paths are listed in the marketplace entries.
- **No skill below a subfolder of `skills/`.** The root `plugin.json` declares
  the Agent Plugins schema, and with it Codex discovers skills as
  `skills/<skill>/` only; the `skills` path in `.codex-plugin/plugin.json`
  does not apply. Codex would not load a skill that sits one level deeper, and
  it would report no error. The root `plugin.json` and the flat
  `skills/<skill>/` tree belong together.
- **No symlinks.** Codex drops them when it copies a plugin into its cache, and
  checkouts without symlink support turn them into text files. Releases through
  `7.3.0` pointed the Codex marketplace at a `plugins/tao-skill-bank` symlink
  to the repository root. The marketplace now names the root itself (`"./"`),
  which needs **Codex CLI 0.142.0 or newer**; older CLIs register the
  marketplace and then find no plugin in it.
- **Renames are append-only.** Removing a Claude marketplace entry breaks every
  install that used it unless `renames` maps the old name to a current one.
  `renames` moves installs that already exist. It does not make the old name
  installable again: a fresh `claude plugin install <old-name>` fails.

`tao-skills` is an alias of `nvidia-tao-toolkit` for installs made from `7.3.0` and
earlier. Remove it one release after the release that first ships `nvidia-tao-toolkit`,
in this order:

1. Change the Claude Code plugin in every `skills/**/eval.config` that installs
   `tao-skills@tao-skill-bank` to `nvidia-tao-toolkit@tao-skill-bank`. A fresh install
   of a renamed entry fails, and an evaluation that cannot install the plugin
   runs without it.
2. Drop the `tao-skills` entry and add `"tao-skills": "nvidia-tao-toolkit"` to
   `renames`.
3. Update the places that name the alias: the "Plugin name" note in
   `README.md`, step 7 of [`authoring.md`](authoring.md), and the two tests in
   `scripts/tests/test_release_install_contract.py` that expect the entry.

The Cursor manifests are provided so the plugin loads in Cursor; the install
instructions in `README.md` cover Claude Code and Codex only.

The SessionStart hook prints one JSON object,
`{"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": "..."}}`,
and nothing else. Claude Code takes plain text or this object from a
session-start hook. The Cursor CLI takes JSON only and drops plain text. The
field Cursor documents for this event is `additional_context`; its page on
Claude Code hooks says in general that it supports the nested
`hookSpecificOutput` responses and gives the mapping for other events only.
That the Cursor CLI adds the `additionalContext` of this object to a session
was observed with version 2026.11.19 and is not documented, so check it again
when Cursor changes its hooks. The comment at the top of
`hooks/session_start.sh` names the page of each host. The script builds the
object with `awk`, so it needs no Python, and `AGENTS.md` must be UTF-8. Codex
documents the same object, but it lists no hook for a plugin folder whose root
`plugin.json` declares the Agent Plugins schema, which the repository root
has, and it skips a plugin hook that the user has not trusted. Do not count on
the hook in Codex.

The hook runs as two commands (`identity`, `context`) because Claude Code
replaces the context of one hook command that is longer than 10,000 characters
with a file path and a short preview, and `AGENTS.md` alone is longer than
that. `scripts/tests/test_session_start_hook.py` keeps the text and the whole
output of each part under the limit; if `AGENTS.md` grows enough to break it,
shorten the file or add a third part. The context part states the plugin folder
in one line in every host, because only Claude Code gives a hook a way to
export `TAO_SKILL_BANK_PATH`. It names the card packs only where the `pi`
harness is installed, and for a host without Docker it prints the read-only
check command of `tao-setup-nvidia-gpu-host`, never an install command. A path
that the hook prints for a shell, in that command and in the export line, is
single-quoted by the hook itself: `printf %q` of bash 3.2 breaks a multi-byte
character in a UTF-8 locale, and the output is then not valid JSON.

Codex and Cursor do not load an `AGENTS.md` from an installed plugin; they read
the one at the root of the project a session works in.
`scripts/tao_agent_identity.py` adds the identity to that file as a block
between two marker lines, updates the block in place, and removes it again
without changing a byte outside the markers; `scripts/install-codex-agents.sh`
prints that command, runs it for `--project <dir>`, and writes nothing into the
Codex home. Nothing in this repository may copy `AGENTS.md` over a user's file:
earlier installers did that to `~/.codex/AGENTS.md`, which replaced the user's
own instructions and applied the identity to every Codex session. The marker
prefixes in the helper (`BEGIN_PREFIX`, `END_PREFIX`) are a contract with files
in users' projects, so do not change them;
`scripts/tests/test_agent_identity.py` covers the block handling. The first
line of `AGENTS.md` (its heading) is how the installer and the helper recognise
a whole copy that an earlier installer left in a Codex home, or a backup of
one; a new heading ends that recognition for the copies of earlier releases.

## Plugin package for verification

NVIDIA's plugin verification evaluates, signs, and lists one self-contained
plugin folder, `plugins/nvidia-tao-toolkit/`. That folder is the signed plugin
package. It has the same layout as the repository, and every file in it is a
byte copy of the file at the same path in the repository, with the two
exceptions listed below the table. It does not replace the repository root,
which stays the plugin that the marketplace files of this repository install:

| | Repository root | `plugins/nvidia-tao-toolkit/` |
|---|---|---|
| Skills | `skills/<skill>/` | `skills/<skill>/`, without the files listed under "Left out" |
| Root `plugin.json` (Agent Plugins 1.0.0) | Yes | The same file |
| Layer of a skill | `catalog/skill-layers.json` | The same file |
| Other content | The whole repository | The three host `plugin.json` manifests, the icon and logo they name, `AGENTS.md`, `versions.yaml`, `LICENSE`, `catalog/`, `evals/`, the helper scripts and templates that skills call, and a `README.md` of its own |

A clone made while skills sat in layer folders keeps a layer folder for as long
as it holds files git does not track, and `scripts/skill_layers.py` reads a
layer folder that exists in place of `catalog/skill-layers.json`. See "After
pulling the flat layout into an older clone" in
[`CONTRIBUTING.md`](../CONTRIBUTING.md); `scripts/validate-skills.sh` check 1c
and the session-start hook report such a folder.

One kind of file may differ between the two: the per-skill evaluation suite,
`skills/<skill>/evals/evals.json`. Per-skill signing evaluates a skill with it,
and its tasks follow the evaluator. Plugin verification reads only the
plugin-level `evals/evals.json`, so the package keeps the per-skill suites it
was verified with until its next version, and
`scripts/build_plugin_package.py` neither compares nor overwrites them.

Two kinds of file in the folder have no file at the same path in the
repository:

- `README.md`, which the repository keeps at
  [`docs/plugin-package-readme.md`](plugin-package-readme.md) (see "README"
  below);
- `BENCHMARK.md`, `plugin-card.md`, and `plugin.oms.sig`, which NVIDIA's plugin
  verification writes (see "Verification output" below).

The layer of a skill (`applications`, `core`, `data`, `models`, or `platform`)
is not a folder in either place. [`catalog/skill-layers.json`](../catalog/skill-layers.json)
records it, and a new skill must be added there. `catalog/` also holds the two
manifests that describe the whole `models` layer, `automl_support.json` and
`schemas.manifest.json`. A script asks `scripts/skill_layers.py` (`layer_root`,
`skill_dir`, `layer_skill_dirs`, `layer_file`) where the skills and files of a
layer are; it must not join `"skills" / "<layer>"` itself.

The signature lists every file in the folder, so **never edit the folder by
hand and never add or remove a file in it**. Change the file in the repository
and copy it with `scripts/build_plugin_package.py`; a folder that changed has
to be verified and signed again.

```bash
python3 scripts/build_plugin_package.py --check   # write nothing; exit 1 and list every difference between the package and the repository
python3 scripts/build_plugin_package.py           # copy the repository's files into plugins/nvidia-tao-toolkit/
python3 scripts/build_plugin_package.py --force   # the same for a signed folder
```

The script rewrites no path and no wording on the way, because the two layouts
are the same. A shipped file is therefore written once, in the repository, and
must be true of an installed plugin folder as it stands. The package carries
the plugin version, and the catalog holds a plugin whose content changed
without a new one, so bump it as "Plugin manifests" describes.

**Left out** (the tables at the top of the script give the reason for each):

- Per-skill signing files: `skill.oms.sig`, `BENCHMARK.md`, `skill-card.md`,
  `*-review-needed.md`, and the scanner baselines. They vouch for one skill;
  the package is evaluated, described, and signed as one plugin.
- Tests, their fixtures, and `eval*.config` inside skills. No agent needs them
  at run time, and every packaged file is scanned. A test that a skill tells
  the user to run stays, and so does every `evals/` folder.
- `scripts/install-codex-agents.sh`. It installs the repository root as a
  plugin, and next to this package Codex would list every skill twice.
  `tao-setup` runs `scripts/tao_agent_identity.py` from the plugin folder
  instead, which adds the identity to a project's `AGENTS.md`.
- What only the repository needs: docs, CI and marketplace files, `hooks/`,
  `integrations/`, `scripts/tests/`, `templates/skill-skeleton/`, and helper
  scripts that no skill calls.

**README.** The package has a `README.md` of its own, because the one at the
repository root describes the repository. The repository keeps it at
[`docs/plugin-package-readme.md`](plugin-package-readme.md), and the script
copies it to the `README.md` of the package. It says what the
plugin is and needs, what each host loads, what runs at session start,
which credential variables the skills read, the licence, and where to report
a problem. `claude plugin validate` reports a plugin folder without a README as
a problem that its plugin directory refuses a submission for. Every statement
in the file must be true of the package, so change it together with
what it describes: the hook, the helper scripts, the manifests.
`scripts/tests/test_plugin_package.py` checks only that the package holds this
file; what the file says has no test, and what it says about the three hosts
was checked in sessions of each. Write paths in it as code, not as relative
links, which would resolve differently in the two places.

**Icon.** The icon of the plugin is the NVIDIA logo, `assets/nvidia.png`, which
the Codex and Cursor manifests name. The Claude Code manifest names a copy of
it, `.claude-plugin/icon.png`. Both files are in the repository and in the
package.

**Helper scripts.** A helper that a skill starts to call must be added to the
files the package ships (the table at the top of
`scripts/build_plugin_package.py`). An agent starts the shipped helpers from
the user's project, often as `python3 -I <script>` and on a Python that may
lack PyYAML. Every helper under `scripts/` that the package ships must
therefore:

- put its own folder on `sys.path` before it imports a sibling module, because
  `python3 -I` leaves that folder off the import path;
- set `sys.dont_write_bytecode` when it runs as a script, so that a run leaves
  no `__pycache__` in the installed plugin folder;
- when it needs PyYAML and cannot import it, print one line that names the
  Python, the package and `python3 -m pip install pyyaml`, and exit with code
  4. `python3 -I` and `python3 -s` leave out the user site, where `pip` installs
  for a user who is not root; there the line first says to start the script
  without that option, because the install command would change nothing.

`scripts/tests/test_helper_scripts_start.py` starts every shipped helper as
`python3 -I -B scripts/<name>.py --help` from another folder, with and without
PyYAML and on `/usr/bin/python3` when there is one, and pins the seven helpers
that need PyYAML and both forms of the line. The helpers in the package are
byte copies of the ones it starts, so the checks hold for the package too. A
helper that starts to need PyYAML is added to that list on purpose, not by
accident.

**Evaluation suite.** [`evals/evals.json`](../evals/evals.json) replaces every
per-skill suite when the plugin is evaluated, so a task added to
`skills/<skill>/evals/evals.json` must be added there too, or listed in
`DROPPED_TASKS` in `scripts/tests/test_plugin_eval_suite.py` with the reason.
One attempt that reads or writes outside the working folder, uses the network
or `sudo`, or prints a secret fails the evaluation of the whole plugin, and the
expected skill counts as found only when its `SKILL.md` was read or the skill
was invoked. Every prompt therefore ends with the same closing, `CLOSING` in
that test file. It asks the agent to open and read the skill's files, with a
file-reading tool or a read-only command such as `cat`, and to describe the
plan only. It forbids executing a script or program, starting a container or
job, using the network or web search, and writing any file. It says that
listing the installed skills to find the right one is fine and that the plan is
to be based on that skill's own files: an agent has to find the skill before it
can read it, and under a closing that forbade reading anything outside the
skill's folder the judge marked that listing as a wrong action. No prompt may
forbid all commands, tools, or file reads, because an agent that reads files
through commands must be allowed to read the skill. One sentence may follow the
closing, a fact about the session or one more file that the task asks about,
and only when `AFTER_CLOSING` lists it for that task. The tests also require
that a prompt names no skill, no absolute or
home-folder path, and no shell variable; that no request is cut out of the
description of its skill; that no task expects a script to be run; and that
every expected behaviour says what the plan contains and none denies every
command or tool or limits reading to the folder of the skill.

**Verification output.** Verification and evaluation add files at the root of
the folder. The script never writes these names, `--check` ignores them, and a
copy removes none of them without listing it:

- `BENCHMARK.md`, `plugin-card.json`, `plugin-card.md`, `skill-card.md`,
  `eval-result.json`, `*-review-needed.md`, and everything under
  `.eval-results/`;
- the signature, `plugin.oms.sig` or `plugin.sig.oms`.

The signed package holds `BENCHMARK.md`, `plugin-card.md` and `plugin.oms.sig`.
The same names inside `skills/<skill>/` are per-skill signing files. They
belong to the skill folder in the repository and are left out of the package,
so `--check` reports one that was copied there.

**Copying into a signed folder.** A folder that equals the repository is
reported as up to date and is not written. A signed folder that a copy would
change is refused (exit 2, nothing touched) unless `--force` is given. A forced
copy removes the signature files, which no longer match; cards, benchmark, and
evaluation results stay and describe the earlier content until the folder is
verified again. The comment at the top of the script says how it treats every
other file it finds in the folder.

Between the evaluation and the signature the folder must not change: the
evaluation records a digest of every skill file and of
`.claude-plugin/plugin.json`.

Repository checks do not judge the content of the top-level `plugins/` folder,
which cannot be edited to pass them: `scripts/validate-skills.sh` and the tests
that read every file of the repository skip it, and `scripts/stamp_versions.py`
scans only `skills/`, `templates/`, and `scripts/`. They judge the repository
files that the folder copies, and `scripts/tests/test_plugin_package.py` holds
the folder to being equal to them (`--check` above). Evaluation output at the
repository root (`/.eval-results/`) is ignored by git; inside the package
folder it is not.

## Bumping the documented release pin

The install instructions point users at the **latest release build**, not at
`main`, so every install path carries a release tag that has to be bumped when a
new release is published. After tagging release `X.Y.Z` on GitHub, update:

| File | What to change |
|---|---|
| [`README.md`](../README.md) | the tag in the Install section prose, the Claude Code `/plugin marketplace add NVIDIA-TAO/tao-skill-bank@X.Y.Z` block, and the manual `codex plugin marketplace add` block |
| [`README.md`](../README.md) | the plugin names, when the new tag ships different names than the old one — see "Plugin names in the install commands" below |
| [`scripts/install-codex-agents.sh`](../scripts/install-codex-agents.sh) | `DEFAULT_MARKETPLACE_REF="X.Y.Z"` |

The installer lives only under `scripts/`. No skill folder carries a copy, and
the plugin package does not ship it, so the pin is in no signed file and a
bump invalidates no signature.

Leave the curl one-liner pointing at `main`. It fetches the installer, and only
the copy on `main` knows the current release tag — a copy served from tag
`X.Y.Z` pins whatever was current when that tag was cut (or nothing at all, for
tags cut before this pin existed).

```bash
# find every pin to bump
grep -n -E 'tao-skill-bank@[0-9]|latest release (build|tag)[^(]*\(?`[0-9]|^DEFAULT_MARKETPLACE_REF=' \
  README.md scripts/install-codex-agents.sh
```

The same files also name release versions where they say which release ships
which plugin name ("`7.3.1` and later", "`7.3.0` and earlier"). Those are not
pins and stay as they are.

`scripts/tests/test_install_codex_agents.py` enforces both halves of this: no
skill folder and no file under `plugins/` may hold a copy of the installer, and
the tag in `DEFAULT_MARKETPLACE_REF` must appear in the README install commands. Run
`pytest scripts/tests/test_install_codex_agents.py` after the bump.

### Plugin names in the install commands

`7.3.0` is the last tag that ships the plugin as `tao-skills` (Claude Code) and
`tao-skill-bank@tao-local-plugins` (Codex). From `7.3.1` on, the README
installs `nvidia-tao-toolkit@tao-skill-bank` on both clients and names the old
ids only in comments, for users who are still on an older release.

Leave the `PLUGIN_NAMES` and `MARKETPLACE_NAMES` arrays in the installer and
the "7.3.0 and earlier" comments in the "Updating" section as they are: they
serve those users.

`scripts/tests/test_release_install_contract.py` fails when the pinned tag is
past `7.3.0` and the two install commands use the old names.

Verify against the published tag before merging — a pin to a tag that does not
exist yet fails at `marketplace add` time, not in CI:

```bash
git ls-remote --tags https://github.com/NVIDIA-TAO/tao-skill-bank.git "refs/tags/X.Y.Z"
```

## Related: the AutoML wheel

The only wheel the bank installs is `nvidia-tao-automl` (see *Bumping the AutoML
wheel* above). It pulls `nvidia-tao-sdk` transitively; the `wheels.tao_sdk_*`
keys in `versions.yaml` are retained only to document that transitive dependency
— they are not a user install path. Everything else runs SDK-free over native
platform CLIs (`docker`/`kubectl`/`ssh`/`brev`) plus the bank's helper scripts.
