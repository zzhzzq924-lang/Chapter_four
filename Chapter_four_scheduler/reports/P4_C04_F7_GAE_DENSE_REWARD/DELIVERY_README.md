# F7 experiment archive

Primary tables, test schedules, frozen instances, validation records, model
checkpoints, recovery states and reports are stored individually. Per-episode
training logs are packaged losslessly in archives/ to keep the repository
practical. Local originals are retained; no training data or episode is omitted.

From the Chapter_four_scheduler directory, restore/verify every raw episode log:

```powershell
python reports/P4_C04_F7_GAE_DENSE_REWARD/tools/unpack_delivery.py
```

delivery_archives.json lists each episode's SHA256 and its archive. Archive
members are constrained to this result directory and all checksums are verified
before restoration. The completed-model report/evaluation entry points can use
the individually saved complete.json and checkpoints without unpacking episodes.

The source of the formal lower training is the original frozen F7 protocol
preserved in failures/protocol_attempt1.json. A duplicate lower_sha keyword in
upper expert archive construction was corrected before BC updates. Current
protocol.json contains that packaging correction and its regression test; data,
model structures, optimizer parameters, rewards, GAE and budgets are unchanged.
protocol_lineage.json explicitly records both protocol digests. Old lower resume
checkpoints retain their original stamp; they were not silently rewritten.

Do not interpret the old-snapshot and current-source pytest runs as one source
environment. Both commands and their independent results are disclosed in
pytest.txt and mechanism_tests.json.
