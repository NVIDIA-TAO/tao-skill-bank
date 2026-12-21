# Class goals

The user specifies the intended class and threshold. Translate that request
into an ordered JSON array in `goals.json`. This illustrative contract checks
precision for a reference class and recall for every other class.

```json
[{"class":"Clear","metric":"precision","target":0.95},
 {"class":"all_defects","metric":"recall","target":0.85}]
```

Use exact class names, or `all_defects` for the lowest score among non-reference
classes. Valid metrics are `precision`, `recall` and `f1`. Targets are fractions
in [0,1] with an inclusive lower bound. The first goal is the primary metric.
Every constraint must hold for the Benchmark to stop training early.

Precision divides correct predictions of a class by its predicted count.
Recall divides the same numerator by its actual count. F1 divides twice
the numerator by the sum of these counts. An undefined score is null in
the per-class output. The numeric contract uses zero for a missing goal
and blocks a pass through `undefined_goals`, even when the threshold is zero.
Every unrecognized answer also blocks a pass. The report's best observed
phase is descriptive. Never tune on Benchmark or route its errors into Train.

A new class list, split or goal requires a new run. Never edit saved state.
