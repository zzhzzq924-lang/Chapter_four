# RP8 clean-clone preflight

The RP18 branch was cloned with `git clone --filter=blob:none --no-checkout`. A Windows checkout of the full repository failed before Python execution because historical report entries contain literal backslashes in their Git paths (for example `Chapter_four_scheduler/reports\P4_C03_H1\...`). This is a pre-existing repository-path issue, not an RP8 result.

The canonical Python package root was therefore checked from the intended `Chapter_four_scheduler` directory. All required production files and RP7 files were present there and imported with the project virtual environment. RP8/RP9 files are committed under this canonical prefix; no historical reports or checkpoints are moved or overwritten.

```powershell
Set-Location D:\河海研究生\大论文\第四章\代码\Chapter_four_scheduler
.venv-u1\Scripts\python.exe -c "import lower,engine,formal_benchmark; print(lower.__file__)"
.venv-u1\Scripts\python.exe -m formal_benchmark.run_rp7_rotating_priority --zero-equivalence
.venv-u1\Scripts\python.exe -m pytest tests/test_rp7_rotating_priority.py -q
```

- `lower/env.py`: present, SHA256 `0799e9aed8b579fc6fa972fd39d476b3d86b8912b51df85d9b97cc7c41d0645b`
- `lower/quality.py`: present, SHA256 `6eaa5e5c1aeb731dd19c0002b7cd41d6eb4db3e510bc8859d2057d157f074bb2`
- `lower/quality_io.py`: present, SHA256 `547c96a3b0a30fcb086f317ba6ba53467c69ffbb52a003161016f6a5c3b4ec51`
- `lower/train.py`: present, SHA256 `e587cfe22bc50c8192dbd7c381e1cba6a22a0c2a97f0f80f072abcd4718ddcd3`
- `upper/ppo.py`: present, SHA256 `53fec683e6a27d683014b331a1863a1c76753dbc0f8e4af0038130b49eeae635`
- `engine/event_env.py`: present, SHA256 `326c0afeb14cdd19bb675f5aa075277549927b2616fc799018d5f097024d9d4d`
- `validation/consistency.py`: present, SHA256 `3b0416f640446ed48f77b4cfd5622c921c62d341973d4edff47659709bcbc11c`
- `diagnostics/rp6/replay.py`: present, SHA256 `c2f8b073fc77e5781ee81e1fc78e26d372bd6a077c9e4c149100c6b2e3951027`
- `formal_benchmark/run_rp7_rotating_priority.py`: present, SHA256 `114e40c1b0655238528e84181b89870f191b2120b0a77227b3581326ee7fcbd1`
- `formal_benchmark/rp7_data.py`: present, SHA256 `abf80c3179b6d91e410cc840e76bbc34f4ab60017471469244220482e4b5473c`
- `lower/rp7_order_env.py`: present, SHA256 `f4b91a64c2d8c726f88ddde659223aac5e6d256b75159d34c0452a6a7c2b6868`