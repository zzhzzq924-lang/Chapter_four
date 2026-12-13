# P4-C04-F8 formal run upload

This branch contains the F8 formal-run reports, model checkpoints, training receipts, and compressed data/artifact archives.

- Protocol: `reports/P4_C04_F8_GAE_DENSE_REWARD/protocol.json`
- Summary: `reports/P4_C04_F8_GAE_DENSE_REWARD/summary.json`
- Full report: `reports/P4_C04_F8_GAE_DENSE_REWARD/F8_完整实验报告.md`
- Acceptance: `reports/P4_C04_F8_GAE_DENSE_REWARD/final_acceptance.json`
- Data quality: `reports/P4_C04_F8_GAE_DENSE_REWARD/data_quality_final.json`
- F7 integrity: `reports/P4_C04_F8_GAE_DENSE_REWARD/f7_integrity_final.json`
- F8 tests: `reports/P4_C04_F8_GAE_DENSE_REWARD/pytest_f8.txt`

The archive is split into 700,000-byte GitHub blobs to stay below API payload limits. Reassemble in lexical order, then extract:

```powershell
Get-ChildItem reports/P4_C04_F8_GAE_DENSE_REWARD/archive_parts/*artifacts*.part* |
  Sort-Object Name | Get-Content -Encoding Byte |
  Set-Content -Encoding Byte P4_C04_F8_GAE_DENSE_REWARD_artifacts.zip
Expand-Archive P4_C04_F8_GAE_DENSE_REWARD_artifacts.zip -DestinationPath .
```

The data archive parts are reassembled the same way using the `*data*.part*` pattern. The raw critic trajectory archives and per-episode trace directories remain in the local result directory because each trajectory archive is ~850 MB and GitHub's regular blob/API limits do not support those files; their SHA-256 and protocol references are recorded in the uploaded receipts.
