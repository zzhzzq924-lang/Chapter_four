# P4-C04-F10 frozen attribution diagnosis

This diagnostic is based on the immutable `chapter-four-final-v1.0` baseline
(`f07448d8b4a41a4818b006aa5d8d3c9b1cdaf6f3`). It performs no training, model
selection, checkpoint writing, or test-instance generation.

Run the replay and controlled matrix with:

```powershell
.venv-u1\Scripts\python.exe -m formal_benchmark.run_f10_diagnosis
```

Rebuild tables/reports from the retained case files without replay:

```powershell
.venv-u1\Scripts\python.exe -m formal_benchmark.run_f10_diagnosis --report
```

The diagnostic uses six F9 holdout instances (`04`, `05`, `11`, `07` and
controls `02`, `08`), both frozen seeds, five allocation arms, and four local
policies. Each generated case is executed by `EventEnv` and independently
checked by `validation.consistency.check_schedule`. Original ECF-CDR3 is read
from the PR #38 frozen result bank; PR #39's later MLF-CDR3 is not used.

The exhaustive allocation arm is capped at 128 combinations. Consequently
`f9_test_04` (64 combinations per seed) is enumerated, while larger spaces are
recorded as skipped rather than sampled or silently truncated.
