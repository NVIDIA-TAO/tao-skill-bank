# Multi-class report

The official initialization and stage commit hooks render `DEFT_REPORT.html`
from the bundled `DEFT_Loop_Report.html` template and recorded artifacts.
The report contains the execution status, measured durations, training set
growth, per-phase class metrics, confusion matrices and evidence paths.

A completed run may still miss its goals. Check the last committed Benchmark
and its support counts. Review reference precision and recall together.
A high precision based on very few predictions can hide poor recall.
Class confusions count separately from false accepts and false rejects.
The final evaluation has no subsequent Proxy or mining stage.

After `finalize_run.py`, verify the terminal status and refresh the report
without launching any model jobs.

```bash
"$PYTHON" "$SKILL_ROOT/scripts/render_report.py" --results-dir "$RESULTS_DIR" --require-terminal
```

For an in-progress run, omit the terminal flag. Review local paths and
annotation prompts before sharing an exported report outside the workspace.
