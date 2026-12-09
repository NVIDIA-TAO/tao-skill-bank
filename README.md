# NVIDIA [TAO Skill Bank](https://github.com/NVIDIA-TAO/tao-skill-bank)

[![NVIDIA Verified Plugin](https://img.shields.io/badge/NVIDIA-Verified%20Plugin-76B900?style=flat&logo=nvidia&logoColor=white)](https://github.com/NVIDIA/skills#plugin-catalog)

Portable agent skills for training, evaluating, and running inference on NVIDIA TAO models. Works with Claude Code, Codex, Gemini CLI, or any coding agent that speaks the [Agent Skills open standard](https://agentskills.io). Most local Docker model/data actions need only Docker plus NVIDIA Container Toolkit; application workflows may declare small host-Python requirements for deterministic state and analysis adapters. Advanced features—job tracking, multi-node, S3 I/O—are built in, not bolted on: platform skills implement a four-verb execution contract over their native CLI with no `nvidia-tao-sdk`. See [Execution: no SDK required](#execution-no-sdk-required).

## Install the NVIDIA Verified Plugin

`nvidia-tao-toolkit` is an NVIDIA Verified Plugin in
the [NVIDIA plugin catalog](https://github.com/NVIDIA/skills/tree/main/plugins/nvidia-tao-toolkit).
Install it where you run your agent:

| Where | Install |
|---|---|
| Codex | [Install plugin](https://chatgpt.com/plugins/plugins_6b0d9efa6640819182beb65c9d5f848c) from the Codex plugin directory, or from the CLI: `codex plugin marketplace add NVIDIA/skills`, then `codex plugin add nvidia-tao-toolkit@nvidia-official` |
| Cursor | [Install from Marketplace](https://cursor.com/marketplace/nvidia/nvidia-tao-toolkit) |
| ClawHub | [View plugin](https://clawhub.ai/nvidia/plugins/nvidia-tao-toolkit), then install it in OpenClaw |
| Claude Code | Run `/plugin marketplace add NVIDIA/skills`, then `/plugin install nvidia-tao-toolkit@nvidia-official` |
| NVIDIA Build | [View plugins](https://build.nvidia.com/agentic-tools/plugins) on build.nvidia.com |

The catalog mirrors the signed package from this repository's `release/latest`
branch, with the plugin card and benchmark results from NVIDIA's plugin
verification. How NVIDIA signs, scans, and evaluates skills and plugins is
documented at [docs.nvidia.com/skills](https://docs.nvidia.com/skills). The
alternative is this repository's own marketplace, pinned to a release tag: see
[Install](#install).

## Branching strategy

`main` is our **development trunk**, not a stable branch — it moves
continuously and can reference pre-release container builds. Each release is
cut onto a **`release/X.Y.Z`** branch, QA'd there, and published as a matching
Git tag on the [Releases page](https://github.com/NVIDIA-TAO/tao-skill-bank/releases).
**Install from the latest published tag** — that is what every command below
pins to — and treat both `main` and an unpublished `release/*` branch as
work in progress. Contributors: see
[CONTRIBUTING.md](CONTRIBUTING.md#trunk-based-development-and-backports) for how
changes flow from `main` into a release.

> **Known issue — internal image gating.** Skills on `main` (and on a
> `release/*` branch before its tag is published) may pin release-candidate
> container images under `nvcr.io/nvstaging/*`. Those are internal builds:
> an external NGC account cannot pull them, however valid its `NGC_KEY`.
> Publishing a release rewrites those pins to public `nvcr.io/nvidia/tao`
> images, so **no published tag pins an `nvstaging` image**. We are working on a
> way to host dev and nightly images publicly; until then, install from the
> latest published tag.

## Install

The skill bank works with both Claude Code and Codex. Pick the runtime you use.

**The commands below install the latest release build, `7.3.1`.** Every install
path pins the marketplace to that tag, so a fresh install gets the same
validated build every time instead of whatever `main` happens to hold. Newer
tags appear on the [Releases page](https://github.com/NVIDIA-TAO/tao-skill-bank/releases);
substitute the tag you want, or use `@main` if you specifically need unreleased
work.

**Plugin name.** Release `7.3.1` and later, and `main`, ship the plugin as
`nvidia-tao-toolkit`, following the `nvidia-<product>` naming NVIDIA uses for its agent
plugins. The commands below match the pinned tag; use the row for what you
install:

| Release | Claude Code | Codex |
|---|---|---|
| `7.3.1` and later, and `main` | `nvidia-tao-toolkit@tao-skill-bank` | `nvidia-tao-toolkit@tao-skill-bank` |
| `7.3.0` and earlier | `tao-skills@tao-skill-bank` | `tao-skill-bank@tao-local-plugins` |

On Claude Code, `tao-skills` stays available as an alias of `nvidia-tao-toolkit` for one
more release, so existing installs keep working. On Codex, the installer script
below picks the right name for whichever release it installs.

### Claude Code (latest dev from this repo)

In a Claude Code session, add the marketplace at the release tag and install the plugin:

```
/plugin marketplace add NVIDIA-TAO/tao-skill-bank@7.3.1
/plugin install nvidia-tao-toolkit@tao-skill-bank
```

That's it — no `git clone`, no `pip install`. The TAO Skill Bank plugin bundles all skills (every model, data, platform, application, and core helper skill). The plugin's [`SessionStart`](hooks/session_start.sh) hook loads the [`AGENTS.md`](AGENTS.md) identity at the start of every session.

### Codex (latest dev from this repo)

Codex setup has **two independent pieces** — the plugin (which surfaces the skills to Codex) and the agent identity, which you add to the `AGENTS.md` of a project you work in. You need both for parity with Claude Code; the second is opt-in and changes only that one file.

Release `7.3.1` and later, and `main`, need **Codex CLI 0.142.0 or newer** (check with `codex --version`). An older CLI registers the marketplace and then reports that the plugin was not found in it.

#### One command (recommended)

```bash
curl -fsSL https://raw.githubusercontent.com/NVIDIA-TAO/tao-skill-bank/main/scripts/install-codex-agents.sh | bash
```

The installer is fetched from `main` on purpose — it is the copy that knows
which tag is current, and it registers the marketplace at that release tag. A
copy fetched from a release tag only knows about refs that existed when the tag
was cut.

…or, if you've already cloned or extracted the repo from a zip, run
`scripts/install-codex-agents.sh` from that directory. The script registers the
marketplace **at the latest release tag** (`7.3.1`), installs the TAO Skill Bank
plugin, and prints the command that adds the agent identity to a project (step 2
of the manual steps below), or says that the release it installed does not ship
the helper for that yet. It's idempotent. Apart from what `codex plugin`
records there for the marketplace and the plugin, it writes nothing into
`~/.codex`, and it never creates or changes `~/.codex/AGENTS.md`. Override the
source with
`TAO_SKILL_BANK_MARKETPLACE=…` and `TAO_SKILL_BANK_REF=…` to use a fork, a
different tag or branch (`TAO_SKILL_BANK_REF=main` for unreleased work), or a
local absolute path:

```bash
cd /absolute/path/to/tao-skill-bank
TAO_SKILL_BANK_MARKETPLACE=/absolute/path/to/tao-skill-bank \
  scripts/install-codex-agents.sh
```

Add `--project /path/to/your/project` to have the script add the identity block
to that project's `AGENTS.md` once the plugin is installed (through the pipe:
`… | bash -s -- --project /path/to/your/project`). That needs `python3` and the
helper `scripts/tao_agent_identity.py`, which the script takes from the release
it installed or from the clone it runs from; when neither has it, the script
says so and leaves the project alone.

Earlier versions of the script copied the identity over `~/.codex/AGENTS.md`,
where it replaced your own global instructions and applied to every Codex
session, and kept the file it replaced as `~/.codex/AGENTS.md.bak.<timestamp>`.
The script no longer touches those files. When it finds such a copy or such
backups, it prints one line that says what is there and what to do. A backup
may hold the identity of an earlier release instead of a file of yours, because
those versions backed up every file that differed from the identity they
installed. The line therefore offers a backup for restoring (`mv`) only when
that backup does not start like the identity. When every backup starts like it,
the line says that they are older copies that can be deleted, and for a copy
that is still in place it gives the command that deletes it (`rm`).

#### Manual steps

If you'd rather drive each step yourself:

**1. Install the plugin.** Either use the VS Code Codex extension's plugin UI (select **NVIDIA TAO Toolkit**), or from the CLI:

```bash
codex plugin marketplace add NVIDIA-TAO/tao-skill-bank@7.3.1
codex plugin add nvidia-tao-toolkit@tao-skill-bank   # tao-skill-bank@tao-local-plugins for 7.3.0 and earlier
```

This installs the bundle to `~/.codex/plugins/cache/<marketplace>/<plugin>/<version>/` (the marketplace segment comes from the `name` field in `.agents/plugins/marketplace.json`, the plugin segment from `.codex-plugin/plugin.json`).

For a local zip or clone, use the absolute path instead of the Git URL, with the plugin name that copy ships:

```bash
codex plugin marketplace add /absolute/path/to/tao-skill-bank
codex plugin add nvidia-tao-toolkit@tao-skill-bank   # tao-skill-bank@tao-local-plugins for a 7.3.0 or earlier copy
```

**2. Load the agent identity (`AGENTS.md`).** The plugin install does **not** load [`AGENTS.md`](AGENTS.md): Codex reads `AGENTS.md` from the project you work in (from the project root down to the working directory) and from `~/.codex`, not from an installed plugin. Pick one:

- **Inside a clone**: `git clone` this repo and launch `codex` from inside the clone. (An older clone that is updated to this layout keeps its old layer folders; "After pulling the flat layout into an older clone" in [`CONTRIBUTING.md`](CONTRIBUTING.md) says how to clear them.) Codex loads `AGENTS.md` from the project root per the [agents.md](https://agents.md/) cross-runtime spec.
- **In your own project** (a block in the project's `AGENTS.md`): run the helper that ships with the plugin from inside the project.

  ```bash
  cd /path/to/your/project
  python3 ~/.codex/plugins/cache/tao-skill-bank/nvidia-tao-toolkit/<version>/scripts/tao_agent_identity.py add
  ```

  A release that predates the helper has no such file; run `python3 scripts/tao_agent_identity.py add --project /path/to/your/project` from a clone of `main` instead.

  - **What it does.** It writes the identity into `AGENTS.md` at the top of the git work tree (in the current directory when there is none; `--project DIR` and `--file PATH` name another target), between a `<!-- BEGIN nvidia-tao-toolkit agent identity … -->` line and an `<!-- END nvidia-tao-toolkit agent identity -->` line. A missing file is created with only the block. An existing file gets the block after its content and one blank line, and every byte that was there stays; nothing is copied over a file and no backup is made. `--dry-run` prints what would change and writes nothing. The helper warns when the file grows past the 32 KiB of project instructions that Codex reads by default (`project_doc_max_bytes`), because Codex drops what follows.
  - **Update.** Run `add` again, for example after you upgrade the plugin: the block is replaced in place and nothing outside the markers changes. `status` says whether the block is there and whether it is the current identity.
  - **Remove.** `remove` in place of `add` deletes the block and the blank line before it. Text you wrote before or after the block stays, and a file that held nothing else is deleted.
  - **What it refuses.** The helper writes nothing when it cannot tell which text is yours: a read-only file, marker lines that do not make exactly one block or that stand inside a fenced code block (an example you wrote), a UTF-16 file, and a file that is itself a copy of the identity.
  - **Before you add it.** The block becomes part of the project's `AGENTS.md`. When that file is tracked in git, the block shows up in the diff and reaches every collaborator and every agent that reads the file. A project that also feeds `AGENTS.md` to Claude Code (a `CLAUDE.md` that imports it, or a link between the two files) gives Claude Code the identity twice, once from the plugin's hook and once from the file.

Cursor reads the same project `AGENTS.md`, so the one block serves Codex and Cursor. Claude Code needs none of this: the plugin's `SessionStart` hook supplies the identity there, and Claude Code does not read `AGENTS.md`.

### Credentials

The skill bank reads credentials from the **session environment** — export what you need in your shell **before launching**, and the session inherits them:

```bash
export NGC_KEY=...            # nvcr.io image pulls
export HF_TOKEN=...           # gated HuggingFace models
```

The vars each skill looks for (export only the ones your workflow needs):

| Var | Used for |
|---|---|
| `NGC_KEY` | `nvcr.io` image pulls — required by almost everything |
| `HF_TOKEN` | gated HuggingFace models / `push_to_hub` |
| `BREV_API_TOKEN` | `tao-run-on-brev` (optional — `brev login` also works) |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `S3_BUCKET_NAME`, `AWS_ENDPOINT_URL`, `AWS_DEFAULT_REGION` | S3 / object-storage I/O via `tao-data-io` (legacy `ACCESS_KEY`/`SECRET_KEY` still accepted) |
| `WANDB_API_KEY`, `WANDB_PROJECT` | WandB experiment logging (AutoML / HF fine-tune) |

Some runtimes (notably Codex) do not reliably inherit shell exports; there, put bare `KEY=value` lines — no `export`, which `docker --env-file` rejects — in your own credential env file and load it with `set -a; source /path/to/.env; set +a`. Unprompted, the agent sources only the fixed user-owned locations (`~/.tao/secrets.env`, `~/.config/tao/.env`); a repo-relative `./.env` or `<workspace>/.env` is loaded only when you point the agent at it. On session start the hook reports which vars it detects in the environment (names only). The agent never reads credential values — it only checks presence, and never writes a credential to a file you did not ask for; registry logins (`docker login nvcr.io`), the one-time enroot credentials install on a SLURM cluster (`~/.config/enroot/.credentials`, which persists your NGC key in plaintext on shared storage), and SLURM job sidecars happen only after you approve them.

When a workflow needs Hugging Face access, get a token from [Hugging Face settings](https://huggingface.co/settings/tokens) and accept the model or dataset license before launch.

If a readiness check reports a missing CLI, container image, backbone, or credential, the TAO skills can often install or stage the missing piece after you approve the action. Ask the agent to continue the original workflow after a blocker is resolved; it should rerun preflight and proceed from the same task.

> **Persisting secrets is your own responsibility.** If you'd rather not re-export each session, keep them in an env file and either source it yourself or point the agent at it; a shell rc or a secrets manager works just as well. The agent never creates that file for you.

### Do I need to install anything else?

Usually there is no up-front setup beyond the chosen platform prerequisites.
Model and data skills run with just `docker run`; platform skills add job
tracking, S3 I/O, and multi-node over their native CLI with no
`nvidia-tao-sdk` — see [Execution: no SDK required](#execution-no-sdk-required).
Application workflows such as People Attribute Search (PAS) DEFT may provision
documented host-Python dependencies into an isolated workspace environment,
but only after the workflow's approval gate. AutoML search (`tao-run-automl`) remains the one
special SDK exception: its Preflight lazily installs the
`nvidia-tao-automl` wheel, whose pin lives in [`versions.yaml`](versions.yaml)
(`wheels.tao_automl_*`).

### Updating

Because the install pins a release tag, `update` / `upgrade` re-fetch **that same
tag** — they do not move you to a newer release. To move to a new release, check
the [Releases page](https://github.com/NVIDIA-TAO/tao-skill-bank/releases) and
re-add the marketplace at the new tag.

**Claude Code:** remove the marketplace, add it again at the new tag, and
install the plugin. Claude Code refuses to re-add a marketplace that is already
registered at another ref, and removing a marketplace uninstalls its plugins.

```bash
claude plugin marketplace remove tao-skill-bank
claude plugin marketplace add NVIDIA-TAO/tao-skill-bank@<new-tag>
claude plugin install nvidia-tao-toolkit@tao-skill-bank   # tao-skills@tao-skill-bank for 7.3.0 and earlier
```

If you installed `tao-skills` and move to `7.3.1` or later, install
`nvidia-tao-toolkit` instead. They are the same plugin, so do not enable both: every
skill would load twice.

If you installed `tao-skill-bank` or `tao-daft-process` from this marketplace
and it follows `main` or a branch, Claude Code switches that plugin to
`nvidia-tao-toolkit` the next time the marketplace updates. `nvidia-tao-toolkit` carries every
skill, including the two that `tao-daft-process` had. Run
`claude plugin install nvidia-tao-toolkit@tao-skill-bank` once so the plugin is listed
and can be updated, and if `tao-skills` is installed as well, run
`claude plugin uninstall tao-skills@tao-skill-bank`.

Restart, or run `/reload-plugins`, to apply. To re-fetch the currently pinned
tag (e.g. after a cache wipe):

```
/plugin marketplace update tao-skill-bank
/reload-plugins
```

If skills look stale (cached contents):

```bash
rm -rf ~/.claude/plugins/cache/tao-skill-bank
```

then re-run `/plugin install`.

**Codex:** moving from `7.3.0` or earlier to `7.3.1` or later changes both the
marketplace name and the plugin name. Removing a marketplace does not remove its
plugins, so remove the old plugin first, or Codex lists every skill twice:

```bash
codex plugin remove tao-skill-bank@tao-local-plugins
codex plugin marketplace remove tao-local-plugins
codex plugin marketplace add NVIDIA-TAO/tao-skill-bank@<new-tag>
codex plugin add nvidia-tao-toolkit@tao-skill-bank
```

Moving between two releases that share names:

```bash
# Codex refuses to re-add a marketplace that is already registered at a
# different ref, so drop the old registration first.
codex plugin marketplace remove tao-skill-bank      # tao-local-plugins if both releases are 7.3.0 or earlier
codex plugin marketplace add NVIDIA-TAO/tao-skill-bank@<new-tag>
codex plugin add nvidia-tao-toolkit@tao-skill-bank          # tao-skill-bank@tao-local-plugins if both releases are 7.3.0 or earlier
```

To re-fetch the tag you are already pinned to:

```bash
codex plugin marketplace upgrade tao-skill-bank     # tao-local-plugins if you are on 7.3.0 or earlier
```

The marketplace name is the `name` field in `.agents/plugins/marketplace.json`
and the plugin name is the one in `.codex-plugin/plugin.json`.
Re-running `scripts/install-codex-agents.sh` does all of these steps for you,
including the cleanup.

If you added the identity block to a project's `AGENTS.md`, run `tao_agent_identity.py add` from the upgraded plugin again in that project to pick up identity changes; it replaces the block in place.

## Getting started (5 minutes)

The quickest way to verify your setup: run a Visual ChangeNet inference on a sample image.

### Prerequisites

```shell
set -a; source /path/to/.env; set +a   # omit if already exported
docker --version
docker run --rm --gpus all nvidia/cuda:12.2.0-base-ubuntu22.04 nvidia-smi
echo "$NGC_KEY" | docker login nvcr.io -u '$oauthtoken' --password-stdin
```

If any check fails, see `skills/tao-run-on-docker/SKILL.md` for install/troubleshooting.

### Smoke test

In a Claude Code session with the plugin installed, ask:

> *"Run Visual ChangeNet inference on this sample image: /tmp/sample.png. Write results to /tmp/vcn-out/."*

The agent will read `skills/tao-train-visual-changenet/SKILL.md` (skill name `tao-train-visual-changenet`, plus its `references/skill_info.yaml` if present), construct a `docker run --gpus all ...` invocation, and execute via Bash. **No Python needed.** No SDK install. Just docker + the plugin. For classify mode, expect per-image PASS/NO_PASS-style predictions and result files under `/tmp/vcn-out/`. For segment mode, expect binary change-mask outputs under the requested results directory.

For more complex workflows, see `skills/tao-run-deft-aoi/SKILL.md`
(`tao-run-deft-aoi`, shorthand `tao-deft-aoi`) for AOI iterative fine-tuning,
`skills/tao-run-deft-pas/SKILL.md` (`tao-run-deft-pas`, shorthand
`tao-deft-pas`) for the self-contained local-Docker People Attribute Search
(PAS) loop,
`skills/tao-run-dinov3-ssl-deft/SKILL.md`
(`tao-run-dinov3-ssl-deft`) for GRIT or multi-task DINOv3 SSL refinement, and
`skills/tao-run-automl/SKILL.md` (`tao-run-automl`) for
hyperparameter optimization. AutoML launch reviews should show the number of
recommendations, metric, search space, expected runtime, and resolved train
image before long-running jobs start.

## What's in the bank

| Layer | Purpose | Examples |
|---|---|---|
| `models` | Network-centric skills: containers, commands, data formats, checkpoints | `tao-finetune-cosmos-reason`, `tao-train-visual-changenet`, `tao-finetune-clip`, `tao-train-dino`, `tao-train-segformer`, … |
| `data` | Data preparation, analysis, and enhancement | `tao-mine-aoi-images`, `tao-analyze-gaps-visual-changenet`, `tao-route-visual-changenet-samples`, `tao-analyze-gaps-vlm-bcq`, `tao-convert-dataset-format`, `tao-validate-dataset-format`, `tao-generate-image-grounding`, `tao-generate-referring-expressions`, `tao-generate-video-reasoning-annotations` |
| `platform` | Where and how jobs run | `tao-run-on-docker` (local daemon or `DOCKER_HOST=ssh://`), `tao-run-on-brev` (instance-based GPU), `tao-run-on-slurm` (remote SLURM cluster), `tao-run-on-kubernetes` (k8s), `tao-run-on-virtualenv` (docker-free local venv), `tao-data-io` (S3/data staging), `tao-setup-nvidia-gpu-host` (host runtime) |
| `applications` | End-to-end workflows composing the layers above | `tao-run-deft-aoi`, `tao-run-deft-pas`, `tao-run-automl-deft-pipeline`, `tao-analyze-changenet-rca`, `tao-train-single-step`, `tao-run-automl`, `tao-finetune-huggingface-model`, `tao-port-huggingface-model`, `tao-run-inference-service` |

Each skill is a directory directly under `skills/` (`skills/<skill>/`) with `SKILL.md` (agent-readable instructions). The layer is not a folder: [`catalog/skill-layers.json`](catalog/skill-layers.json) records the layer of each skill. Optional `references/skill_info.yaml` provides structured metadata (container image, per-action command/mode/inputs/outputs) the agent uses to construct the container command; optional `scripts/` bundles supporting code.

The `core` layer is not a second copy of the skill bank. It holds the small helper/router skills — capability discovery, launch intake, artifact handling — that ship to every runtime alongside the layer skills. Canonical model, data, platform, and application skills live once, each in its own `skills/<skill>/` folder; do not add symlinks or copies of them under `skills/`.

## Execution: no SDK required

Job tracking, S3 I/O, multi-node training, and failure-classified retries are
all built into the bank — there is **no `nvidia-tao-sdk`**. Every platform skill
implements the same **four-verb consumer contract** (`submit`/`status`/`logs`/
`cancel`) over its native CLI (`docker`, `kubectl`, `ssh`+`sbatch`, `brev`, or
the vendored virtualenv runner):

- **Job tracking** — `scripts/tao_job_record.py` mints a job id and binds
  `results_dir` before launch (record-then-launch), then records state
  transitions in a fixed vocabulary.
- **S3 / data staging** — the `tao-data-io` skill stages inputs (storage tiers
  A/B/C) and uploads results.
- **Multi-node** — the SLURM/K8s multi-node templates in `templates/` plus the
  NCCL probe (`scripts/nccl_allreduce_probe.py`).
- **Retries** — infra-vs-program failure classification lives in
  `tao-launch-workflow` (prose the agent applies, not a brittle regex table).

These need only the platform CLI plus the bank's helper scripts — no wheel to
install. The **one** exception is AutoML hyperparameter search
(`tao-run-automl`), which uses the `nvidia-tao-automl` wheel (and its transitive
`nvidia-tao-sdk` dependency) to pick each next config; its Preflight installs
the right extra on first use. The pins live in [`versions.yaml`](versions.yaml)
(`wheels.tao_automl_*`).

## Contributing a new skill

> **Read first:** [`docs/skill-requirements.md`](docs/skill-requirements.md) —
> the **must-follow** rules for naming, frontmatter, size, `evals/evals.json`,
> and the security-scanner gotchas that block at signing. CI errors and
> signing-pipeline blockers are called out separately. Treat this as the
> authoritative gate list; [`docs/authoring.md`](docs/authoring.md) is the
> longer walkthrough.

See [`docs/authoring.md`](docs/authoring.md) for the full authoring guide. The minimum viable skill is just `SKILL.md` — `references/skill_info.yaml` and friends are optional and only added when they earn their keep.

In brief:

1. Pick the layer (`models`, `data`, `platform`, `applications`) and create the skill at `skills/<skill>/`. The layer is not a folder: add the skill's name to its layer in [`catalog/skill-layers.json`](catalog/skill-layers.json).
2. Copy a template from [`templates/skill-skeleton/`](templates/skill-skeleton/) — `minimal/` for the bare path, `model/`, `data/`, `platform/`, or `workflow/` for richer scaffolding.
3. Fill in frontmatter and SKILL.md body. Body must contain a `## Quick Start` section, a `docker run` block, or a link to `references/skill_info.yaml`.
4. Add `evals/evals.json` (required for Tier-3 signing — see [`docs/skill-requirements.md`](docs/skill-requirements.md) § 2.3). `eval.config` is optional and only needed if you want live-execution coverage.
5. Add the skill path to [`.claude-plugin/marketplace.json`](.claude-plugin/marketplace.json) under `nvidia-tao-toolkit` and its `tao-skills` alias, and to [`.cursor-plugin/plugin.json`](.cursor-plugin/plugin.json). Codex finds every `skills/<skill>/` folder itself.
6. Do not add a mirror of the skill under `skills/` or a second entry for it under the `core` layer; the core helper skills route to the canonical skill folders.
7. Validate with `scripts/validate-skills.sh` before submitting a PR. On a branch that carries the plugin package, also run `python3 scripts/build_plugin_package.py --check`: a new skill, or a change to a file the package ships, is copied into `plugins/nvidia-tao-toolkit/` in the same PR (see [`docs/maintenance.md`](docs/maintenance.md), "Plugin package for verification").

## Repository structure

```
tao-skill-bank/
├── .claude-plugin/
│   ├── marketplace.json              # Claude Code marketplace: the nvidia-tao-toolkit plugin and its skill paths
│   └── plugin.json                   # plugin manifest (name, version, metadata; no skill paths)
├── hooks/
│   ├── hooks.json                    # SessionStart hook registration (two parts, each under the output cap)
│   └── session_start.sh              # emits agent guidance; reports credential vars present in the env
├── .codex-plugin/
│   └── plugin.json                   # Codex plugin manifest
├── .agents/
│   └── plugins/marketplace.json      # Codex marketplace entry
├── .cursor-plugin/
│   ├── marketplace.json              # Cursor marketplace entry
│   └── plugin.json                   # Cursor plugin manifest (lists every skill path)
├── plugin.json                       # plugin manifest at the root (Agent Plugins schema; the same file as in the package)
├── versions.yaml                     # single source of truth: container images + AutoML wheel versions
├── catalog/
│   ├── skill-layers.json             # the layer of every skill: applications, core, data, models, platform
│   ├── automl_support.json           # manifest of the models layer: AutoML support per model and action
│   └── schemas.manifest.json         # manifest of the models layer: actions and schemas per model
├── evals/evals.json                  # plugin-level evaluation suite (replaces the per-skill suites when the plugin is evaluated)
├── README.md
├── docs/
│   ├── skill-requirements.md         # must-follow rules: naming + signing gates (read first)
│   ├── authoring.md                  # guide for adding new skills
│   └── maintenance.md                # version bump procedure for versions.yaml
├── templates/skill-skeleton/         # copy-paste starting points (minimal + per-layer)
├── scripts/
│   ├── validate-skills.sh            # CI validator
│   ├── verify-standalone.sh          # end-to-end smoke (docker-only path)
│   ├── install-codex-agents.sh       # one-shot Codex install: marketplace + plugin; says how to add the identity to a project
│   ├── tao_agent_identity.py         # adds, updates, removes the identity block in a project's AGENTS.md (Codex, Cursor)
│   ├── build_plugin_package.py       # copies the repository's files into plugins/nvidia-tao-toolkit/, the package NVIDIA's plugin verification signs; --check compares the two
│   └── migrate-to-version-keys.py    # one-shot: literal nvcr.io paths → versions.yaml keys
└── skills/
    └── <skill>/                      # one folder per skill, directly under skills/; no layer folders, no mirrored skill symlinks
```

## CI

The repo runs three CI suites in parallel:

- **NV-ACES skill evaluation** (`.skill-eval.yml`) — Tier 1/2 quality scoring, security scan.
- **Skill execution eval** — runs each skill's `eval.config` on a real GPU runner.
- **`validate-skills`** (`scripts/validate-skills.sh`) — marketplace path resolution, every skill in one layer of `catalog/skill-layers.json`, no mirrored skills under `skills/`, frontmatter, body has runnable info, no SDK leaks, hook references resolve.

PRs must pass all three before merge.

## Design rules

- **Docker-native first.** Every model/data skill should be runnable with just `docker run` + the contents of `SKILL.md`. Platform skills add tracking/staging/multi-node via the four-verb contract — no SDK.
- **Generic docker conventions live once** in `skills/tao-run-on-docker`. Other skills defer to it for `--gpus`, NGC auth, mount patterns, data-root relocation, etc.
- **No SDK in the bank.** `tao_sdk`-specific imports and `sdk.create_job`/`build_entrypoint` calls are allowed only under `skills/tao-run-automl` (it keeps the `nvidia-tao-automl` wheel + its transitive SDK). `scripts/validate-skills.sh` enforces this.
- **Minimum-viable skill is `SKILL.md` only.** Add `references/skill_info.yaml` only when multi-action structured metadata earns its keep.
- **One canonical location per skill.** Every skill lives only at `skills/<skill>/` and belongs to one layer in `catalog/skill-layers.json`; the `core` layer is for helper/router skills, not mirrored copies.
- **Prefer portability over cleverness.** A skill that works across three coding agents is more valuable than a skill that works perfectly in one.

## License

Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

This code is dual-licensed with documentation/skills/assets under the CC-BY-4.0 AND source code under Apache-2.0 license terms. The full license texts are in [LICENSE](LICENSE).
