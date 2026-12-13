"""Future gated F8 five-method evaluation and reporting."""
from pathlib import Path
import csv, gzip, json, time
import numpy as np
from .f7_report import METHODS as F7_METHODS, path as f7_path, readgz as f7_readgz
from .f7_report import f6
from .f7_runtime import load_agent, upper_rollout, FactoryCache
from .unified import sha256, check_result
from .common import schedule_from_dict
from evaluation.metrics import compute_metrics

METHODS = ("GA", "DE", "CDR3", "F4 PPO-MAPPO", "F8 PPO-MAPPO")


def _write_gz(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf8") as stream:
        json.dump(payload, stream, ensure_ascii=False, separators=(",", ":"))


def evaluate_f8(output_dir, seed=20268411):
    """Reuse only the four frozen historical methods and execute 36 F8 runs."""
    output_dir = Path(output_dir); cases = output_dir / "test" / "cases"
    bank = f6.f5.test_bank(); started = time.perf_counter(); total = 0
    for algorithm in METHODS[:-1]:
        for current_seed in ((None,) if algorithm == "CDR3" else (20268411, 20268413)):
            for key, instance in bank.items():
                source = f7_path(algorithm, current_seed, key)
                source_obj = f7_readgz(source); check_result(instance, source_obj["result"])
                destination = cases / algorithm / ("deterministic" if current_seed is None else str(current_seed)) / (key + ".json.gz")
                _write_gz(destination, dict(algorithm=algorithm, seed=current_seed, instance=key,
                    result=source_obj["result"], seconds=source_obj["seconds"],
                    timing_source="F7 frozen historical record", source_path=str(source)))
                total += 1
    lower_path = output_dir / "lower" / str(seed) / "best.pt"
    upper_path = output_dir / "upper" / str(seed) / "rl_best.pt"
    lower_sha = sha256(lower_path); upper_sha = sha256(upper_path)
    lower = load_agent(lower_path, "lower"); upper = load_agent(upper_path, "upper")
    for key, instance in bank.items():
        begin = time.perf_counter()
        result = upper_rollout(upper, lower, instance, lower_sha, cache=FactoryCache(lower, lower_sha))
        check_result(instance, result)
        _write_gz(cases / METHODS[-1] / str(seed) / (key + ".json.gz"),
                  dict(algorithm=METHODS[-1], seed=seed, instance=key, result=result,
                       seconds=time.perf_counter() - begin, lower_sha=lower_sha, upper_sha=upper_sha))
        total += 1
    receipt = dict(total=total, new=18, historical=126, legal=total,
                   lower_sha=lower_sha, upper_sha=upper_sha,
                   seconds=time.perf_counter() - started)
    (output_dir / "evaluation_complete.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")
    return receipt


def report_f8(output_dir):
    output_dir = Path(output_dir); rows = []; bank = f6.f5.test_bank()
    for algorithm in METHODS:
        for current_seed in ((None,) if algorithm == "CDR3" else (20268411, 20268413)):
            for key, instance in bank.items():
                path = output_dir / "test" / "cases" / algorithm / ("deterministic" if current_seed is None else str(current_seed)) / (key + ".json.gz")
                with gzip.open(path, "rt", encoding="utf8") as stream: obj = json.load(stream)
                cmax = check_result(instance, obj["result"])
                metrics = compute_metrics(instance, schedule_from_dict(obj["result"]["schedule"]))
                rows.append(dict(algorithm=algorithm, seed=current_seed or "deterministic", instance=key,
                                 Cmax=cmax, HR_wait=metrics.W_HR, seconds=obj["seconds"], legal=True))
    with (output_dir / "per_instance_seed_results.csv").open("w", encoding="utf8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    means = []
    for algorithm in METHODS:
        values = [row["Cmax"] for row in rows if row["algorithm"] == algorithm]
        means.append(dict(algorithm=algorithm, mean_Cmax=float(np.mean(values)), std_Cmax=float(np.std(values)),
                          legal_rate=1.0, n_records=len(values)))
    with (output_dir / "main_five_comparison.csv").open("w", encoding="utf8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(means[0])); writer.writeheader(); writer.writerows(means)
    (output_dir / "summary.json").write_text(json.dumps(dict(methods=means, records=len(rows), legal=len(rows)), indent=2) + "\n", encoding="utf8")
    return means
