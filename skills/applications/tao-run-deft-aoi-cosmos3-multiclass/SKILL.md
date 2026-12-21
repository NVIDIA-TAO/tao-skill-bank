---
name: tao-run-deft-aoi-cosmos3-multiclass
description: >
  Run Cosmos3 DEFT for paired AOI inspection with user-defined class names,
  per-class precision, recall or F1 goals, Proxy-driven image mining and LoRA.
  Use for multi-class inspection and read-only workspace checks with exact
  class labels. Route binary inspection to tao-run-deft-aoi-cosmos3.
license: Apache-2.0 AND CC-BY-4.0
compatibility: Full TAO skill bank, Python 3.11+, NumPy, PyArrow, PyYAML, platform CLI and Cosmos Framework.
metadata:
  author: NVIDIA Corporation
  version: "0.2.0"
allowed-tools: Read Task Bash Write
tags:
- application
- workflow
- deft
- aoi
- cosmos
---

# tao-run-deft-aoi-cosmos3-multiclass

## Scope

Start with a zero-shot Benchmark. The user provides paired images and labels.
The agent can derive the vocabulary and prepare the workspace metadata after
confirming the reference class and goals. No initial training set is required.

Example request

> Inspect my paired images in ~/workspace. Use Clear as the reference class.
> Target 95% precision for Clear and at least 85% recall for each other class.
> Run multi-class DEFT for up to three rounds.

Use the full bank below. All script paths are relative to this skill root.
In the examples, WS and WORKSPACE refer to the same workspace. R and
RESULTS_DIR refer to the same new or resumed run directory.

## Installation

Install this application as part of the full TAO skill-bank root, not as only
the companion skill folders: a usable install places `skills/`, `scripts/`,
`templates/`, and `versions.yaml` under the same `TAO_SKILL_BANK_PATH`. Any
install that ships only the skill folders, for example an agent plugin or
skills-only install, must also provide the bank-level scripts, templates, and
`versions.yaml` and point `TAO_SKILL_BANK_PATH` at their common root before
running `scripts/resolve_tao_model.py`. Run bundled validation with the skill
Python so dependencies match runtime: `PYTHON=$(bash scripts/deft_python.sh); "$PYTHON"
-m unittest discover -s tests`. Resolve network mode first. Missing
air-gap imports are a hard stop; network-enabled setup lives only in
`references/network-bootstrap.md`.

## Execution Contract

Treat a run as a disk-backed state machine.

1. Preserve every explicit user value and show the source of each effective
   value (`user`, `spec`, or `default`) in the Pre-Flight Summary.
2. Ask which installed platform to use. Do not select Docker, SLURM,
   Kubernetes, Brev, virtualenv, or an external platform by default.
3. Resolve network mode, then read exactly one of `references/air-gap.md` or
   `references/network-bootstrap.md`. Run the selected platform skill's
   Preflight and stop on a missing system/native-CLI prerequisite.
4. Before any mutation or launch, invoke `tao-launch-workflow` and show its
   launch review plus this skill's Pre-Flight Summary. Wait for one explicit
   approval.
5. After approval, set `PYTHON=$(bash scripts/deft_python.sh)` and initialize
   `${RESULTS_DIR}/deft_state.json` once with
   `"$PYTHON" scripts/init_deft_state.py --classes "$WS/classes.json" --goals "$WS/goals.json"`. Require `--base-model-path` to name
   the prepared Qwen3-VL PTM, freeze the image with `--framework-image-digest`,
   and pass its container URI with `--framework-container`. Pass the exact GPU model reported by the
   selected platform's Preflight through `--gpu-model` (include accelerator
   memory when available), plus the resolved network mode/source and selected
   absolute Python. Never reinitialize a resumed run or edit
   `deft_state.json` by hand.
6. Before every stage, after context compaction, and before a completion claim,
   run `"$PYTHON" scripts/deft_context.py --state ... --stage ...`. Use its durable
   `next_stage` and the state file's `status`,
   `current_iteration`, `iterations.*.status`, `stage_completed`, and latest
   `events` entry to resume. Do not infer progress from assistant prose or
   from an artifact that is not recorded in state.
7. Run every command that can install, fetch, log in, or launch a local
   container through `"$PYTHON" scripts/deft_exec.py --state ... -- <command>`. In an
   air-gap it rejects egress/package operations and enforces no-pull. Remote
   platforms must apply the equivalent immutable no-pull/offline policy.
8. Submit each GPU stage through the chosen platform's four verbs:
   `submit` / `status` / `logs` / `cancel`. The `submit` verb must open the
   job-record before native launch; the returned id is the only launch handle.
   Poll the backend, not the job-record, and map state to
   `PENDING RUNNING COMPLETE ERROR CANCELED UNKNOWN`.
9. Commit every completed or failed DEFT stage with
   `"$PYTHON" scripts/commit_stage.py`. It verifies the stage inputs and atomically
   updates both the resume snapshot and ordered `events` array in state.
   `commit_stage.py --stage train` requires `--framework-config` with the saved
   Hydra `config.yaml`. Every
   executed-stage commit requires a positive, measured `--duration-sec`: use
   backend elapsed wall time for submitted jobs and a host wall-clock timer for
   inline stages. A documented `--skip` may record `0`; negative durations are
   always rejected.
10. Claim completion only after `"$PYTHON" scripts/finalize_run.py` verifies final
   Benchmark evidence, successfully commits `loop_stop`, and a fresh
   read of `deft_state.json` shows `status == "complete"`,
   `version == 6`, non-empty `final_artifacts`,
   `iterations.baseline.status == "complete"`, and the final iteration's
   `status == "complete"`.

Never place secrets in a spec, command, transcript, job-record, or chat. Check
credential presence only. Credentials come from the
user's exported shell environment or from a user-approved env file —
`~/.tao/secrets.env`, `~/.config/tao/.env`, or a path the user points at, never
one merely found in the workspace — loaded with
`set -a; source /path/to/.env; set +a`. Never print the file's contents or any
credential value.

## Cosmos3 Model Contract

- Model skill: `tao-finetune-cosmos-reason`.
- Supported canonical base models:
  - `nvidia/Cosmos3-Nano` — default;
  - `nvidia/Cosmos3-Edge` — only when explicitly requested;
  - `nvidia/Cosmos3-Super` — only when explicitly requested.
- Normalize the user aliases `nano`, `edge`, and `super` to those canonical
  IDs. Preserve any variant selected in the prompt. When no variant is
  selected, use Nano.
- Give hardware recommendations for the selected variant and report when the
  available compute is insufficient. If the prompt asks for a variant
  recommendation based on hardware or workload, recommend one with the
  tradeoff, but require an explicit selection before state initialization.
  Never silently switch or fall back to another variant.
- Resolve actions with `resolve_tao_model.py`, then `cosmos_workflow.py
  resolve --backend cosmos-framework --workload training`.
- Keep the selected canonical ID as source-model lineage, but do not pass the
  native online checkpoint directly to Framework.
- The published Cosmos Reason 3 reasoners ship in Cosmos3's own native Omni
  format (`model_type="cosmos3_omni"`), which Framework cannot load. After
  launch approval and before baseline evaluation, run
  `"$PYTHON" <model_skill>/scripts/prepare_cosmos3_vlm_checkpoint.py`
  to convert the selected reasoner into a Qwen3-VL safetensors PTM, or validate
  and reuse an existing prepared output.
- Use the prepared PTM consistently for zero-shot evaluation, Framework Train,
  Inference, and DCP vision loading. The model being trained is still the
  selected Cosmos Reason 3 reasoner — keep its canonical ID as checkpoint
  lineage; the Qwen3-VL PTM is only the on-disk format Framework consumes.
- Nano may use the helper's packaged Qwen3-VL default. Edge and Super require
  a variant-specific, validated VLM base; never reuse Nano's conversion
  arguments.
- Pass helper `--backend cosmos-framework`; use the resolved Framework
  image/digest for `--runtime-image`/`--runtime-image-digest` and the same
  immutable image for Train, Evaluate, and Inference. Never copy its pin here.
- Train with `cosmos-framework-train --sft-toml=/tao/config/train.toml`;
  Evaluate with `cosmos-framework-evaluate --config /tao/config/evaluate.toml`;
  use the public Framework inference entrypoint for standalone inference.
- Render Train through `"$PYTHON" scripts/render_cfw_sft.py` and each role's
  Evaluate TOML through `"$PYTHON" scripts/render_cfw_evaluate.py`. Never reuse a packaged
  workspace TOML: the renderers/submitters fail closed on stale backend paths,
  tokenizer/generation-era fields, or missing Framework-native keys.
- Train keeps `model.attn_implementation="cosmos"` because `sdpa` collapses
  Framework LoRA SFT to the majority label on this image. Evaluate uses `sdpa`
  because its Hugging Face loader rejects `cosmos`.
- Framework Train writes a native DCP checkpoint and a saved Hydra `config.yaml`
  beside it. Record both; iteration Evaluate sets `model.config_file` to that
  `config.yaml`, never the input SFT TOML, and uses the prepared PTM for vision.
  The next Train sets `checkpoint.load_path` to the preceding DCP. Commit the
  DCP right after a successful Train and clear checkpoints before an intentional retrain.
- Every spec is a nested dictionary serialized to TOML. Never write literal
  flat dotted keys into a spec.
- Do not mount user data over `/workspace`; Framework is installed there.
- Run every Docker container with a writable host mount as the invoking
  UID:GID with `USER`, `LOGNAME`, `HOME=/tmp`, and read-only host
  passwd/group databases. The submit helpers add automatic read-only identity
  mounts for absolute model, annotation, media, config, and checkpoint paths.
  See `references/cosmos-reason.md` and
  `references/tao-mine-aoi-images.md`.

Read `skills/models/tao-finetune-cosmos-reason/SKILL.md`, its
`references/skill_info.yaml`, and the selected Framework backend contract
before authoring a spec. Replace every dataset/output path with the chosen
platform's compute-frame path and preserve the selected model variant.

## Multi-class contract

Use the user's exact, case-sensitive class names in the human prompt, final
assistant answer, training records and predictions. Do not add prefixes,
translate names, or collapse defects to a single category. Each ShareGPT
record has two images in [inspection, golden reference] order and exactly
two turns (human and gpt). The human prompt lists the allowed names. Proxy
and Benchmark require unique, filesystem-safe IDs.

Read [data layout](references/data-layout.md). Start with a read-only scan
using `scripts/check_annotations.py` for the three roles. Confirm which
class represents a non-defect and the desired goals. If supplied, validate
`classes.json` with `scripts/preflight.py --workspace "$WS"`. Report counts,
missing classes, path issues and conflicts. Stop here for scan-only requests.
Prepare missing metadata only after approval. Never infer labels from filenames.

## KPI isolation

Only Proxy mistakes drive RCCA and routing. Benchmark is frozen before the
first evaluation. It gates the loop at baseline and after each training
iteration. Never mine or tune settings using Benchmark failures.
Use the first goal as the primary metric. All remaining goals are constraints.
An undefined goal or any invalid prediction blocks a pass. Class names are
literal. The reserved group `all_defects` uses the minimum across all classes
except the configured reference class. See [metric contract](references/metric-contract.md).

## Workspace Contract

```text
workspace/
├── annotations/                 # user-supplied
│   ├── benchmark_kpi.json
│   ├── proxy_kpi.json
│   └── mining_pool.json
├── classes.json                 # vocabulary and reference class
├── goals.json                   # ordered, user-approved goals
├── images/                      # user-supplied
└── specs/                       # produced by this workflow, after approval
    ├── train_spec.toml
    ├── evaluate_spec_proxy.toml
    └── evaluate_spec_benchmark.toml
```

Per-role evaluate specs are preferred over one shared `evaluate_spec.toml`;
both are accepted. See `references/data-layout.md`.

The user supplies annotations and images. The specs are **not** an input to
ask for: render them with this application's Framework renderers after the
approval gate and before `init_deft_state.py`, which refuses to initialize
without them. A workspace carrying its own specs is valid data input, but every packaged
TOML is stale evidence: regenerate Train, Proxy Evaluate, and Benchmark
Evaluate specs with this checkout's Framework renderers. Their absence is
normal and is never a reason to stop and ask the user for a TOML file.

Non-default paths are valid when passed explicitly to
`scripts/init_deft_state.py`; downstream stages must read the recorded paths
instead of re-inferring conventions. Record absolute host/compute-frame
artifact paths under `${RESULTS_DIR}/baseline` or
`${RESULTS_DIR}/iterN`.

Read `references/data-layout.md` for the dataset roles, allowed source
categories, and commercial-training eligibility.

## Launch Intake and Pre-Flight

Read `references/preflight.md` and run every ordered check:

1. select and preflight the platform;
2. resolve workspace, annotations, media root, and `max_iterations`;
3. validate multi-class ShareGPT and Proxy/Benchmark/Mining target isolation;
4. hash and freeze Benchmark annotations;
5. resolve current Framework and data-services images from `versions.yaml`;
6. plan its Qwen3-VL PTM conversion and platform-visible output;
7. check only required environment-variable presence;
8. render Framework Train / Proxy Evaluate / Benchmark Evaluate TOML specs;
9. verify compute shape and path visibility from the selected platform;
10. run the model/platform launch preflight;
11. show the full Pre-Flight Summary and stop for approval.

No results directory, state file, spec mutation, dependency install, image
pull, or native launch is allowed before this gate, except the TAO policy's
small-Python-helper remediation.

## Workflow

The full transition graph is in `references/pipeline-and-state.md`.

The frozen Benchmark gate is always evaluated before any Proxy work. Proxy
evaluate and RCCA exist only to seed the next iteration's mining, so they run
only when the gate is unmet. A run that passes the gate stops without spending
a Proxy evaluation.

Baseline starts with zero-shot frozen Benchmark evaluation of the unmodified
base model, which establishes the zero-shot KPI:

1. `evaluate_benchmark`
2. `benchmark_metrics` — stop here when the gate already passes.
3. `evaluate_proxy` — only when the gate is unmet.
4. `proxy_rcca`

Run `scripts/analyze_gaps.py --state "$R/deft_state.json" --results-json "$RAW" --evaluation-role "$ROLE" --output-dir "$OUT"` on the native single-shard
Framework `general/results.json`. The exact ID join rejects missing or extra
answers. Use `benchmark_metrics/` or `proxy_rcca/` under the phase directory.
Commit Benchmark aggregates only. Before every `proxy_rcca` commit write
`proxy_rcca/RCCA_Report.md` using the bundled template and manifest. Include
defect-to-defect confusions and invalid predictions in the analysis.

For each `iterN` when the frozen Benchmark gate is unmet:

1. `routing` — use only the preceding Proxy `mistakes.json`. Join to Proxy
   by ID to write mining targets JSON and filepath parquet.
2. `anomalygen` — commit an explicit `--skip` with duration zero and the
   reason "Mining only". Only class-labeled pairs in the approved pool
   may be added to Train.
3. `data_mining` — use `tao-mine-aoi-images`, the approved top-K and cosine
   floor, class matching and filepath history. Follow [mining](references/tao-mine-aoi-images.md).
4. `assemble_data` — run `emit_mined_sharegpt.py` and
   `assemble_training_json.py`. Preserve original pairs and labels. Seed
   later rounds only with the previous committed Train list.
5. `validate_data` — run `validate_sharegpt.py --classes "$WS/classes.json"`
   with `--require-files` and `validate_split_contract.py` with the frozen
   hash and (from round two) previous Train. Check vocabulary and lineage.
6. `train`
7. `evaluate_benchmark`
8. `benchmark_metrics` — stop here when the gate passes or
   `N = max_iterations`.
9. `evaluate_proxy` — only when the loop continues.
10. `proxy_rcca`

`init_deft_state.py` writes the first `DEFT_REPORT.html`; every successful
`commit_stage.py` call then refreshes it through the deterministic
`scripts/render_report.py` post-commit hook. Stop when the Benchmark contract
passes, `max_iterations` is reached, or a hard stop occurs. For an ordinary
stop, run `"$PYTHON" scripts/finalize_run.py` with the explicit reason, then run
`"$PYTHON" scripts/render_report.py --require-terminal` after optional token alignment.
Follow `references/REPORT_RENDERING.md`; never delegate or hand-author report
rendering.

## Stage References

Read the stage-to-producer/reference table in
`references/scripts-and-agents.md` before each stage.

## Hard Stops

Commit an error stage and do not auto-retry for: invalid disk state; a rich or
non-exact training label; a JSONL or non-array annotation input; a
native Omni at a Framework boundary; stale TOML; an invalid Framework DCP; or
a missing saved Train Hydra `config.yaml`;
missing/ambiguous mined-to-source alignment; missing/tampered mining history,
cross-iteration mined filepath duplication; target overlap among
Proxy/Benchmark/Mining; a generated Train target outside Mining
output, or overlapping Proxy/Benchmark; a changed Benchmark hash; any Benchmark
error used for routing; missing/empty mining output; a checkpoint outside
the iteration result tree; an invalid nested TOML spec; unknown evaluator
ground truth; or a program error.

Infrastructure errors may follow the chosen platform skill's bounded retry
policy with a new job-record linked by `--retry-of`; the DEFT stage is committed
only once, after a successful terminal backend result.
