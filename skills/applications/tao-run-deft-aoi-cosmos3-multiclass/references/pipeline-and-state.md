# Cosmos3 DEFT Pipeline and State

## Transition graph

The frozen Benchmark gate is evaluated first, before any Proxy work. Proxy
evaluate and RCCA run only when the gate is unmet, because their sole purpose
is to seed the next iteration's mining targets. When the gate passes there is
no next iteration, so the run stops without spending a Proxy evaluation.

```text
baseline/evaluate_benchmark
  -> benchmark_metrics
       -> loop_stop                         (KPI met)
       -> evaluate_proxy                    (KPI unmet)
  evaluate_proxy
  -> proxy_rcca
  -> iter1/routing

iterN/routing
  -> anomalygen                          (documented mining-only skip)
  -> data_mining
  -> assemble_data
  -> validate_data
  -> train
  -> evaluate_benchmark
  -> benchmark_metrics
       -> loop_stop                         (KPI met or N=max_iterations)
       -> evaluate_proxy                    (continuing)
  evaluate_proxy
  -> proxy_rcca
  -> iterN+1/routing
```

A completed iteration therefore ends at `benchmark_metrics` when the gate
stopped the run, and at `proxy_rcca` when it continued. The final iteration of
any run has Benchmark artifacts but no Proxy artifacts.

Every successful or failed stage has exactly one state update and one ordered
event. The bundled `commit_stage.py` owns that write.

## Baseline

1. Zero-shot evaluate the unmodified base model on frozen Benchmark with
   exact-output prompting and compare the entire trimmed answer with one declared class.
   This establishes the zero-shot KPI every later iteration is compared against.
2. Analyze Benchmark with `analyze_gaps.py --evaluation-role benchmark`; write
   `metrics_summary.json` and `metric_result.json`. Commit the configured
   metric only at `benchmark_metrics`.
3. Stop here when the gate passes: the base model already meets the KPI and no
   training is warranted.
4. Only when the gate is unmet, zero-shot evaluate the same base model on Proxy
   with identical prompting and generation settings.
5. Analyze Proxy results with `--evaluation-role proxy`. Keep every Proxy mistake, including
   class confusions and unrecognized responses.
6. Before committing `proxy_rcca`, write `proxy_rcca/RCCA_Report.md` from the
   three machine artifacts using `references/RCCA_REPORT_TEMPLATE.md` and pass
   it with `--rcca-report`; `references/rcca-artifact-manifest.json` is the
   machine-readable source for artifact requirements and state fields.

Baseline may stop immediately when the Benchmark gate passes. Baseline does not
count against `max_iterations`.

## Iteration

1. Route all Proxy errors using the original ID join. Commit the mining targets.
2. Record a zero-duration `anomalygen --skip` for this mining-only application.
3. Follow `tao-mine-aoi-images.md` to select unused pairs from the same class.
4. Run `emit_mined_sharegpt.py --emit-relative` with the recorded media root
   and mining source. Keep the original target, golden image and exact label.
5. Run `assemble_training_json.py --new-json <mined> --dedupe` with both
   evaluation sets as separate `--validation-json` arguments. Add
   `--previous-json` with the prior Train file after the first round.
6. Validate with `validate_sharegpt.py --classes "$WORKSPACE/classes.json" --require-files`
   and `validate_split_contract.py` using the frozen manifest and previous Train.
7. Train from the base PTM on the first round. Resume the preceding DEFT DCP
   thereafter. Evaluate Benchmark and commit its aggregate result. Evaluate
   Proxy and prepare RCCA only if another iteration is needed.


After approval and before the baseline gate, prepare the selected native Omni
reasoner once as a Qwen3-VL safetensors PTM with the model skill's
`prepare_cosmos3_vlm_checkpoint.py`, or let that helper validate and reuse the
same provenance-bearing prepared output. Framework baseline Evaluate and Train
consume that PTM. Iteration evaluation consumes the native DCP, Train's saved
Hydra `config.yaml`, and the same prepared PTM as the vision checkpoint; there
is no additional post-Train checkpoint-conversion stage.
Pass helper `--backend cosmos-framework`; its `--runtime-image` and
`--runtime-image-digest` use the same immutable Framework image that runs Train,
Evaluate, and Inference.

Each training list contains the preceding list, if any, plus newly mined pairs.

## State

`deft_state.json` is the only persistent loop record. Initialize it once with
`init_deft_state.py`, then mutate it only through `commit_stage.py`; never
hand-edit or reinitialize it. It contains:

- state schema version 6, the prepared Qwen3-VL PTM path, and the immutable
  Framework image/digest;
- immutable run identity, results directory, metric contract, execution
  policy, selected Python, and maximum iterations;
- platform, model, image, spec, annotation, media-root, compute, and mining
  configuration;
- the frozen Benchmark SHA-256;
- one `iterations.<label>` object whose `stage_completed` matches the latest
  successful event for that label;
- absolute artifact paths under `${RESULTS_DIR}/<label>`;
- terminal `final_artifacts` only after validated finalization;
- an `events` array with a strict, monotonically increasing `seq`, UTC
  timestamp, iteration, stage, `ok|error|skipped`, non-empty summary, explicit
  `skip_reason` on skips, measured positive duration for executed stages,
  non-negative duration for skips, and context-token placeholder.

Before every stage, re-read `deft_state.json`. Use the latest event plus
`iterations.<label>.status` and `stage_completed` to resume. A failed stage may
be retried after its cause is fixed; the retry becomes a new state event.

## Stage commit examples

All paths are absolute.

```bash
"$PYTHON" "$SKILL_ROOT/scripts/commit_stage.py" \
  --results-dir "$RESULTS_DIR" --iter-label iter1 --stage train \
  --best-ckpt "$RESULTS_DIR/iter1/train/checkpoints/epoch_10" \
  --framework-config "$RESULTS_DIR/iter1/train/config.yaml" \
  --training-spec "$WORKSPACE/specs/train_spec.toml" \
  --duration-sec "$STAGE_DURATION_SEC" \
  --summary "first mined-data Cosmos3 LoRA SFT completed"
```

```bash
"$PYTHON" "$SKILL_ROOT/scripts/commit_stage.py" \
  --results-dir "$RESULTS_DIR" --iter-label baseline \
  --stage benchmark_metrics \
  --benchmark-metrics-summary \
    "$RESULTS_DIR/baseline/benchmark_metrics/metrics_summary.json" \
  --metric-result \
    "$RESULTS_DIR/baseline/benchmark_metrics/metric_result.json" \
  --duration-sec "$STAGE_DURATION_SEC" \
  --summary "frozen Benchmark KPI analyzed"
```

```bash
"$PYTHON" "$SKILL_ROOT/scripts/commit_stage.py" \
  --results-dir "$RESULTS_DIR" --iter-label "$LABEL" \
  --stage proxy_rcca \
  --proxy-gaps-summary "$RESULTS_DIR/$LABEL/proxy_rcca/gaps_summary.json" \
  --false-accepts "$RESULTS_DIR/$LABEL/proxy_rcca/false_accepts.json" \
  --false-rejects "$RESULTS_DIR/$LABEL/proxy_rcca/false_rejects.json" \
  --rcca-report "$RESULTS_DIR/$LABEL/proxy_rcca/RCCA_Report.md" \
  --duration-sec "$STAGE_DURATION_SEC" \
  --summary "Proxy RCCA analyzed and next-iteration targets identified"
```

Re-read `deft_state.json` before constructing each next command and continue
from its latest event and `stage_completed` value.

## Stop and completion

For an ordinary stop, run `"$PYTHON" scripts/deft_context.py --stage finalize`, then
`"$PYTHON" scripts/finalize_run.py` after a completed `benchmark_metrics`. Pass exactly
one stop reason:

- `--stop-reason metric_met` when the final Benchmark result passes; or
- `--stop-reason max_iterations` when a non-passing completed `iterN` has
  `N >= max_iterations`.

For a hard stop, commit the failed stage with `--status error` and halt. The
state becomes `failed`; a failed terminal run is not KPI completion.

`finalize_run.py` renders the report before committing `loop_stop`; the commit
validates and records that report and refreshes it again. After optional token
alignment, run `"$PYTHON" scripts/render_report.py --require-terminal` once so the final artifact contains the
aligned evidence. The final completion claim requires
a fresh state read showing `status == "complete"`, a complete baseline, and a
complete final iteration. A hard-stop claim instead requires
`status == "failed"`.
