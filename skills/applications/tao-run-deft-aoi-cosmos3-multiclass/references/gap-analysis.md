# Proxy analysis and Benchmark scoring

Check that the evaluator finished successfully. Locate the single native
`general/results.json` for this stage. Set ROLE to proxy or benchmark and
OUT to the phase's proxy_rcca or benchmark_metrics directory, respectively.

```bash
"$PYTHON" "$SKILL_ROOT/scripts/analyze_gaps.py" \
  --state "$RESULTS_DIR/deft_state.json" --results-json "$RAW" \
  --evaluation-role "$ROLE" --output-dir "$OUT"
```

The evaluator joins native video_id to the recorded annotation id. It uses
full_response when present, otherwise response. Compare the whole trimmed
answer, preserving case. Missing, extra or duplicated IDs stop scoring.
Null and unrecognized answers enter the INVALID column.

Benchmark emits only metrics_summary.json and metric_result.json. Proxy
emits gaps_summary.json, mistakes.json and four disjoint error lists.

| File | Meaning |
|---|---|
| false_accepts.json | Another class predicted as the reference class |
| false_rejects.json | Reference predicted as another declared class |
| class_confusions.json | A mistake between two non-reference classes |
| unknown_predictions.json | No recognized class |

Join mistakes to the Proxy annotations by id. Review all four categories
before writing RCCA_Report.md and routing to the next mining stage.
