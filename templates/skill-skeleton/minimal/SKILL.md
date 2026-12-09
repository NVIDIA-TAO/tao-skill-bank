---
# New skill: copy this folder to skills/<skill-name>/ (skills are flat, there is
# no layer folder) and add <skill-name> to the list of its layer (applications,
# core, data, models or platform) in catalog/skill-layers.json, which records
# the layer of every skill. See docs/authoring.md for the other steps. Delete
# this comment when done.
name: REPLACE-WITH-SKILL-NAME
description: >-
  One-to-three-sentence description of what the skill does and when to use it.
  Use when the user asks to "REPLACE-WITH-INTENT-1", "REPLACE-WITH-INTENT-2",
  or mentions REPLACE-WITH-DOMAIN-TERMS. Include literal trigger phrases the
  user is likely to say.
license: Apache-2.0 AND CC-BY-4.0
# OPTIONAL — fill in when authoring (validator warns if missing):
# compatibility: Describe runtime requirements only — what the user must have installed (docker, CLI, Python packages, env vars). Do NOT mention agent harness; the skill bank is harness-agnostic.
# metadata:
#   author: Your Name
#   version: "0.1.0"
# allowed-tools: Read Bash    # Pre-approve tools the skill needs frequently to reduce user prompts.
---

# Skill Name

> **Standalone install?** If this session was not initialized by the TAO skill bank plugin, run the `tao-setup` skill first (host preflight, credentials, cross-skill discovery).

## Quick start

```bash
docker run --gpus all --rm \
  -e <REQUIRED_ENV_VARS> \
  -v /path/to/input:/input \
  -v /path/to/output:/output \
  <container_image> \
  <command>
```

See `nvidia-tao-toolkit:tao-run-on-docker` for `docker run` conventions (NGC auth, --gpus, mount patterns).

## Inputs

What the user must provide.

## Outputs

What the skill produces and where to find it.

## Credentials

Env vars the container reads at runtime.

- **`<VAR_NAME>`** — what it's for.

## Known pitfalls

| Symptom | Cause | Fix |
|---|---|---|
| ... | ... | ... |
