# F7 initialization and scope audit

- Actual local import root: `D:/河海研究生/大论文/第四章/代码/Chapter_four_scheduler/`.
- Python: `.venv-u1/Scripts/python.exe`, Python 3.12.10, PyTorch 2.13.0+cpu.
- engine.event_env, lower.f3_release_policy, upper.f3_trial_policy and upper.f7_gae resolve inside this complete project, not GitHub's duplicate root paths.
- Pre-F7 code and historical reports were backed up to `F7_before_backup_20261213.zip` (438720012 bytes), outside the project, before new files were added. The backup/virtual environment are not part of the GitHub delivery.
- Lower features remain `f3-dag-descendant-release-lookahead-v2`, 36 local features. Upper remains `f4-real-trial-feedback-v2`, 35 packed factory features.
- Lower RP4 source SHA256 for 20268411: `cd613788b159a8d88db1bcf32680451f00e6b8270d7629b98147c71b17f517de`.
- Lower RP4 source SHA256 for 20268413: `0948e33b59a60219bc3e723eb08b9a0484e5b622ce8f95d77e482d426cdf3f38`.
- The inherited Actors reproduced the original six-parent validation means exactly: 83.33333333333333 and 85.0. Critic is newly initialized in the same structure. Adam is fresh; this is not optimizer-continuous RP4 continuation.
- New validation means at point 0 over all 12 frozen validation parents: 93.16666666666667 (411), 93.5 (413). These use fixed round-robin allocation only for lower validation, not for the final full hierarchical test.
- 278 unique historical parent/single-factory contents and 1426 historical projections were indexed. Training projections have zero overlap with that indexed projection set, zero overlap with validation projections, and cover all 60 training parents. Original train/validation parents are reused only in their original partition.
- 20 original pre-training mechanism tests passed, including real lower/upper gradient updates, frozen raw GAE targets, physical-step lambda semantics, telescoping reward, cache equivalence and recovery-state/RNG replay. After fixing the duplicate lower_sha expert-archive field, an additional full-BC-phase smoke test was added; all 21 tests passed before restarting the formal upper phase. This packaging-only protocol revision is disclosed under failures/, with the original protocol and failed-attempt artifacts retained.
- No GA/DE search, historical comparator inference, crossed-layer diagnostic, ablation, or test-based checkpoint selection is part of F7 training.
