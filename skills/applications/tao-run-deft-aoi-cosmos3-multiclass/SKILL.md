---
name: tao-run-deft-aoi-cosmos3-multiclass
description: >
  Run multi-class DEFT on a paired AOI workspace using Cosmos3 Nano, typed
  OK or NG CODE answers, class-specific KPI constraints, mining and LoRA.
  Use for "Run DEFT on ~/workspace" when the standard annotation files
  contain typed defect labels. Also supports read-only dataset inspection.
license: Apache-2.0 AND CC-BY-4.0
compatibility: Full TAO skill bank with sibling tao-run-deft-aoi-cosmos3, Linux Python 3.11+, Docker with NVIDIA GPU support, Cosmos Framework.
---

# Multi-class DEFT for paired AOI

## Discover the workspace

Use the supplied path or the current directory when requested. Work from this
skill's root. Read references/operator-guide.md for the input and output layout.
Run `python3 scripts/preflight.py --workspace "$WS"` before starting jobs.
Report the three counts, typed vocabulary, missing classes and conflicts.
Honor a scan-only request by stopping here. Do not guess labels from filenames.
Do not launch the binary workflow for typed data.

Read the full bank's AGENTS.md, the selected platform preflight, the sibling
tao-run-deft-aoi-cosmos3/references/cosmos-reason.md for model preparation
and the applicable network policy. Use the selected host's absolute paths.
The Docker runner here targets a GPU host, including Docker on Brev. Keep the
model and outputs under the workspace for evaluation mounts. Do not stage
AnomalyGen. Never submit proxy or benchmark records for training.

Collect unresolved decisions together. Show platform, GPU allocation, model,
network mode, authorized training source, maximum rounds, sample budget,
ordered goals, epochs per round and output directory. Honor explicit settings. Get the normal
preflight confirmation before starting GPU work. Do not ask users for TOML.
Explain that words like Normal map to OK and each defect maps to its exact
NG CODE. Never assume a customer's threshold from example data.

## Execution

Create a unique results directory R under WS for an approved new run.
Save goals.json as an array, primary first, then constraints. Use exact
class names, Normal, or all_defects (minimum across classes). Each entry
has class, metric (precision, recall or f1), target in [0,1] and operator >=.
When all_defects is first, rank the entire group by its lowest class score.
The remaining goals are constraints. Use a fresh results directory for new
goals and keep any locked Benchmark decision unchanged.
For example only, use the following for a two-goal 98% / 90% request.

```json
[{"class":"Normal","metric":"precision","target":0.98},
 {"class":"all_defects","metric":"recall","target":0.90}]
```

Run `python3 scripts/deft.py init --workspace "$WS" --goals "$R/goals.json" --iterations "$N" --results "$R"`
once. Then use `python3 scripts/deft.py status --results "$R"` before each
action and after reconnecting. Check job records and the platform before
resubmitting. A status is the **next** required action, not proof that a job
exists. Never edit deft_state.json. Run all scripts from this application,
including the typed renderer and submitter, in preference to binary siblings.

For each job, inspect `--help`, render the concrete config, run the submitter
without --execute to check the plan, then with --execute to submit. Record
backend_ref and job_id. Follow the platform submit/status/logs/cancel contract.
On Docker save the container's log to the job directory, verify exit code and
expected artifacts. Stop on failure and report the last valid stage. No
prediction, score or checkpoint may be invented. Keep dry runs separate.

1. **proxy** — Evaluate the base model for baseline, otherwise the current
   iteration checkpoint. Set label to baseline or iterN and job directory to
   R/label/proxy. Use scripts/render_cfw_evaluate.py and
   scripts/submit_cfw_evaluate.py with proxy_kpi.json. Use the matching
   training Hydra config.yaml, writable action export directory and prepared
   base model for DCP evaluation. Keep the typed system prompt, 32 token
   output budget and both ordered images. Join evaluator answers by exact
   annotation ID into a JSON object of ID to raw answer. Fail on duplicate,
   missing or extra IDs, retaining null for an explicitly invalid response.
   Do not parse a defect from the ground truth. Commit with
   `python3 scripts/deft.py proxy --results "$R" --predictions "$ANSWERS"`.
2. **mine** — Read proxy/metrics.json mistakes from the latest completed
   evaluation. Use tao-mine-aoi-images on those Proxy queries and only
   unused, training-authorized candidates from mining_pool.json. Convert
   measured cosine matches to a JSON object keyed by original pool AOI path,
   with values mapping Proxy IDs to cosine scores. Preserve that file and
   the mining parameters. Run
   `python3 scripts/deft.py mine --results "$R" --similarity "$MATCHES" --limit "$BUDGET"`.
   Match the true class, prioritizing escaped defects and unmet classes.
   Investigate empty results before using --exhausted for verified exhaustion.
   Report actual count, including shortfalls. New iterN/assemble/train.json
   is cumulative. Do not insert extra rows.
3. **train** — Use scripts/render_cfw_sft.py and scripts/submit_cfw_train.py
   on iterN/assemble/train.json, writing to iterN/train. Use the supplied
   Cosmos Framework templates and typed adapter. Pass the agreed epoch
   count explicitly to the training renderer. The DeepPCB example uses
   `--num-epochs 1` for each cumulative list. Verify the rendered step
   budget before submission. Use the preceding DCP
   for continuation. Only after verified training success and a usable DCP
   run `python3 scripts/deft.py train --results "$R" --checkpoint "$DCP"`.
4. **benchmark** — Freeze the model named by best_label and best in the
   state. Evaluate benchmark_kpi.json exactly once in R/benchmark. Use the
   same ID join as Proxy, then
   `python3 scripts/deft.py benchmark --results "$R" --predictions "$ANSWERS"`.
   Never use Benchmark outcomes for mining, ranking or retraining.
5. **complete** — Report stop reason, independent KPI verdict, selected
   model and the absolute path of R/DEFT_REPORT.html. A completed run may
   miss the targets. Recover a missing report with
   `python3 scripts/deft.py report --results "$R"` without rerunning a job.

Use `python3 -m unittest discover -s tests -v` for the offline contract tests.
Their fixtures do not measure model quality.

## Optional matched-budget controls

For a controlled study, train one common initial LoRA checkpoint from a
fixed subset of mining IDs. Record the exact JSON array of those IDs.
Initialize both arms in separate directories with
`--initial-ids "$IDS" --checkpoint "$SEED_DCP"`. The baseline then evaluates
that checkpoint, and subsequent train lists retain those records. Use
`--sampling targeted` for DEFT and `--sampling random --seed 42` for its
control. For the random arm, omit --similarity and set --limit to the
actual number added by DEFT at that round. Keep the same optimizer budget,
input order convention, inference settings, held-out data and checkpoint
policy. If early stopping prevents an exact match, report the actual
budgets instead of claiming equal compute. Measure zero-shot separately.

## Native output formats

Use Python with NumPy and PyArrow for mining. For the single-shard 7.2
Framework evaluator, pass the action's sole `**/general/results.json` as RAW.
Check Docker exit and the output before committing. A direct Docker
TAO_API_JOB_ID warning may affect status logging only. The typed submitter
mounts a compatibility bridge only for the affected 7.2 image digest.

```bash
python3 scripts/native_results.py answers "$ANNOTATION" "$RAW" "$JOB/answers.json"
```

For each targeted iteration set D to iterN/mining. Use the same SigLIP
encoder for Proxy error AOIs and unused pool AOIs. Preserve both embedding
tables as target_embeddings.parquet and source_embeddings.parquet, and the
native deduplicated neighbors as mined_raw.parquet. Write D/mapping.json
with these four keys (example values below). Use the exact filepath column
as keys, mapping pool paths to original AOI strings and query paths to
Proxy IDs. Record the approved topn and cosine floor before evaluation.

```json
{"paths":{"/data/images/m.png":"images/m.png"},"queries":{"/data/images/p.png":"p"},"topn":1,"floor":0.9}
```

```bash
python3 scripts/native_results.py matches "$D/mapping.json" "$D" "$D/similarity.json"
```

The converter recomputes cosine scores and intersects each query's top
neighbors with the native hits. Apply the same-class and history filters
in the mine step. Retain the outputs and record any shortfall. In a
matched comparison, defer every Benchmark job until all arms are locked.
