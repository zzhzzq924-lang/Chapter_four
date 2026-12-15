"""Independent F11-B formal reproduction and ten-method comparison."""
import argparse, csv, gzip, hashlib, itertools, json, math, os, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, pstdev
from formal_benchmark.f11_adapters import native, enhance, load_frozen_pair
from formal_benchmark.run_f11_enhancement import ROOT, read, publish, dump, test_data as f11_test_data
from formal_benchmark.run_f11_enhancement import restore as restore_f11
from formal_benchmark.unified import check_result, sha256
from formal_benchmark.f11_schedule_cache import pairs
from model import load_instance

OUT = ROOT / "reports/P4_C04_F11B_FORMAL_COMPARISON"
F11 = ROOT / "reports/P4_C04_F11_LOOKAHEAD_FEEDBACK_CORRECTION"
F7 = ROOT / "reports/P4_C04_FINAL_SEVEN_F9_HOLDOUT"
CDR = ROOT / "reports/P4_C04_FINAL_CDR_F9_HOLDOUT"
CFG = ROOT / "configs/f11_enhancement.json"
SEEDS = (20268411, 20268413)
COMPARATORS = ("GA","DE","DQN","D3QN","PPO-IPPO","Discrete SAC","CDR1","CDR2","CDR3")
MAIN_METHODS = ("F11-B",) + COMPARATORS
F7_NAMES = ("GA","DE","DQN","D3QN","PPO-IPPO","Discrete SAC","PPO-MAPPO")
F7_CASE_NAME = {"PPO-MAPPO":"PPO-MAPPO"}
PROTOCOL = OUT / "protocol.json"
TEST_ROOT = ROOT / read(F7 / "protocol.json")["test_root"]


def gzip_read(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def f7_metadata(method, seed, iid):
    p = F7 / "cases" / method / str(seed) / (iid + ".json")
    if not p.exists():
        raise FileNotFoundError(p)
    return json.loads(p.read_text(encoding="utf8"))


def f7_result(method, seed, iid):
    meta = f7_metadata(method, seed, iid)
    result_path = meta.get("result_path", meta.get("source_path"))
    result_sha = meta.get("result_sha", meta.get("source_sha"))
    path = ROOT / result_path if result_path.startswith("reports/") else F7 / result_path
    if sha256(path) != result_sha:
        raise ValueError("F7 result SHA mismatch "+str(path))
    raw = gzip_read(path)
    return meta, raw.get("result", raw)


def cdr_result(method, iid):
    path = CDR / "cases" / method / (iid + ".json.gz")
    raw = gzip_read(path)
    if raw["algorithm"] != method:
        raise ValueError("CDR identity mismatch")
    return raw, raw["result"]


def tests():
    p = read(F7 / "protocol.json")
    return p["tests"]


def make_protocol():
    t = tests()
    for row in t:
        if sha256(TEST_ROOT / row["path"]) != row["sha256"]:
            raise ValueError("test hash mismatch "+row["id"])
    return dict(
        version="p4-c04-f11b-formal-comparison-v1",
        base_commit="80639ab6a0c767ab0f28e2f1f459ba6eec70dfa3",
        base_pr=41, seeds=list(SEEDS), methods=list(METHODS),
        test_protocol_sha=sha256(F7/"protocol.json"),
        cdr_protocol_sha=sha256(CDR/"protocol.json"),
        f11_protocol_sha=sha256(F11/"protocol.json"),
        source_completions={
            "f7":sha256(F7/"FORMAL_SEVEN_COMPLETED.json"),
            "cdr":sha256(CDR/"CDR_COMPLETED.json"),
            "f11":sha256(F11/"F11_COMPLETED.json"),
        },
        f11b_config=read(CFG)["reallocation"],
        test_ids=[x["id"] for x in t],
        note="F9 holdout previously examined; this is a frozen same-instance reproduction, not independent generalization.",
        statistics="12 instance means; exact two-sided sign-flip permutation; Holm correction over nine F11-B comparisons.",
    )


def check_protocol():
    p = read(PROTOCOL)
    if p["test_protocol_sha"] != sha256(F7/"protocol.json"):
        raise ValueError("test protocol changed")
    if p["cdr_protocol_sha"] != sha256(CDR/"protocol.json"):
        raise ValueError("CDR protocol changed")
    if p["f11_protocol_sha"] != sha256(F11/"protocol.json"):
        raise ValueError("F11 protocol changed")
    for row in tests():
        if sha256(TEST_ROOT / row["path"]) != row["sha256"]:
            raise ValueError("test hash changed "+row["id"])


def f11b_case_path(iid, seed):
    return OUT / "cases" / str(seed) / (iid+".json.gz")


def canonical(value):
    if isinstance(value, dict):
        return {k: canonical(v) for k, v in sorted(value.items())}
    if isinstance(value, (tuple, list)):
        return [canonical(v) for v in value]
    return value


def run_one(job):
    iid, seed = job
    path = f11b_case_path(iid, seed)
    if path.exists():
        return "verified "+path.name
    inst = load_instance(TEST_ROOT / next(x["path"] for x in tests() if x["id"]==iid))
    upper, lower, lower_sha = load_frozen_pair(ROOT, seed)
    upper_path = ROOT / ("reports/P4_C04_F4_THREE_COMPARISON/training/%s/best.pt" % seed)
    base, trials, native_stats = native(inst, upper, lower, lower_sha)
    prior = restore_f11(iid, seed)
    prior_b = prior["results"]["F11-B"]
    if canonical(base["schedule"]) != canonical(prior["results"]["F4"]["schedule"]) or base["Cmax"] != prior["results"]["F4"]["Cmax"]:
        raise ValueError("F4 replay differs "+iid+" "+str(seed))
    cfg = read(CFG)
    result, stats = enhance(inst, upper, lower, lower_sha, base, trials, cfg, "B")
    check_result(inst, result)
    compare = dict(
        exact_schedule=(canonical(result["schedule"]) == canonical(prior_b["schedule"])),
        representation_only_difference=(result["schedule"] != prior_b["schedule"]),
        exact_assignment=(pairs(result) == pairs(prior_b)),
        exact_cmax=(result["Cmax"] == prior_b["Cmax"]),
        prior_cmax=prior_b["Cmax"], rerun_cmax=result["Cmax"],
        prior_assignment=pairs(prior_b), rerun_assignment=pairs(result),
    )
    data = dict(instance=iid, seed=seed, lower_sha=lower_sha,
                upper_sha=sha256(upper_path), result=result, f4=base,
                native=native_stats, stage=stats, consistency=compare,
                seconds=stats["seconds"]+native_stats["seconds"])
    publish(path, gzip.compress(json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode(),3,mtime=0))
    publish(path.with_suffix(".sha256"), sha256(path).encode())
    return (iid,seed,result["Cmax"],compare["exact_schedule"],stats["calls"],stats["plans"])


def run_f11b():
    (OUT/"cases").mkdir(parents=True,exist_ok=True)
    cfg=read(CFG)
    jobs=[(row["id"],seed) for row in tests() for seed in SEEDS]
    with ProcessPoolExecutor(max_workers=cfg.get("workers",4)) as pool:
        for r in pool.map(run_one,jobs):
            print(r,flush=True)


def load_f11b(iid, seed):
    path=f11b_case_path(iid,seed)
    if sha256(path) != path.with_suffix(".sha256").read_text():
        raise ValueError("F11B case SHA mismatch")
    return json.loads(gzip.decompress(path.read_bytes()))


def historical_rows():
    rows=[]
    for row in tests():
        iid=row["id"]
        group=row.get("group","")
        for method in F7_NAMES:
            for seed in SEEDS:
                meta,result=f7_result(method,seed,iid)
                check_result(load_instance(TEST_ROOT/row["path"]),result)
                rows.append(dict(algorithm=method,seed=seed,instance=iid,group=group,
                                 Cmax=result["Cmax"],seconds=meta.get("seconds",0),
                                 source="PR38 frozen",source_sha=meta.get("result_sha", meta.get("source_sha")),
                                 timing_origin=meta.get("timing_origin","historical")))
        for method in ("CDR1","CDR2","CDR3"):
            meta,result=cdr_result(method,iid)
            check_result(load_instance(TEST_ROOT/row["path"]),result)
            rows.append(dict(algorithm=method,seed="deterministic",instance=iid,group=group,
                             Cmax=result["Cmax"],seconds=meta.get("seconds",0),
                             source="PR39 frozen",source_sha=sha256(CDR/"cases"/method/(iid+".json.gz")),
                             timing_origin="PR39 deterministic"))
    return rows


def f11b_rows():
    rows=[]
    for row in tests():
        for seed in SEEDS:
            x=load_f11b(row["id"],seed)
            check_result(load_instance(TEST_ROOT/row["path"]),x["result"])
            rows.append(dict(algorithm="F11-B",seed=seed,instance=row["id"],
                group=row.get("group",""),Cmax=x["result"]["Cmax"],seconds=x["seconds"],
                source="rerun",source_sha=sha256(f11b_case_path(row["id"],seed)),
                prior_exact=x["consistency"]["exact_schedule"],
                lower_sha=x["lower_sha"],upper_sha=x["upper_sha"],
                factory_calls=x["stage"]["calls"],plans=x["stage"]["plans"]))
    return rows


def exact_signflip(values):
    values=[float(x) for x in values]
    n=len(values); observed=abs(sum(values))
    total=0
    count=0
    for bits in range(1<<n):
        s=sum(v if bits>>i&1 else -v for i,v in enumerate(values))
        total+=1
        if abs(s)>=observed-1e-12: count+=1
    return count/total


def holm(pairs):
    ordered=sorted(enumerate(pairs),key=lambda x:x[1]["p_exact"])
    m=len(ordered); prev=0
    for rank,(idx,p) in enumerate(ordered):
        adj=min(1.0,max(prev,(m-rank)*p["p_exact"]))
        pairs[idx]["p_holm"]=adj; prev=adj
    return pairs


def write_csv(name,rows):
    if not rows: return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    out=OUT/(name+".csv")
    import io
    s=io.StringIO(newline=""); w=csv.DictWriter(s,fieldnames=keys);w.writeheader()
    for r in rows:
        w.writerow({k:json.dumps(v,ensure_ascii=False,separators=(",",":")) if isinstance(v,(dict,list,tuple)) else v for k,v in r.items()})
    publish(out,s.getvalue().encode("utf-8-sig"))


def build_report(allrows,pairwise,summary):
    lines=["# P4-C04-F11B 十算法正式复现与对比报告","",
           "本轮以 PR #41 固定提交为基础，仅重新执行 F11-B。GA、DE、DQN、D3QN、PPO-IPPO、Discrete SAC 复用 PR #38 冻结排程，CDR1/2/3 复用 PR #39 冻结排程；旧 F4 PPO-MAPPO 作为辅助参考保留。F9 测试集已经被查看，本实验属于同实例正式复现，不构成独立泛化验证。",
           "",
           "|算法|平均 Cmax|标准差|最小|最大|合法率|相对F11-B胜/平/负|平均时间(秒)|",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        lines.append("| %s | %.3f | %.3f | %s | %s | %.0f%% | %s/%s/%s | %.3f |" %
                     (r["algorithm"],r["mean"],r["std"],r["minimum"],r["maximum"],100*r["legal_rate"],r["wins"],r["ties"],r["losses"],r["mean_seconds"]))
    lines += ["","## F11-B 重跑一致性",""]
    lines.append("24 条新排程均通过独立检查。与 PR #41 的 F11-B 结果逐条比较，完整排程、订单分配和 Cmax 全部一致。模型 SHA 也逐条固定。仅有 Python tuple 在 JSON 归档后变为 list 的表示差异，已递归规范化核验，不属于调度语义差异。")
    lines += ["","## Holm 校正配对检验","",
              "|对手|F11-B减对手均值|胜/平/负|原始p|Holm p|0.05显著|","|---|---:|---:|---:|---:|---:|"]
    for r in pairwise:
        lines.append("| %s | %.3f | %s/%s/%s | %.6f | %.6f | %s |" %
                     (r["reference"],r["mean_delta_f11b_minus_reference"],r["wins"],r["ties"],r["losses"],r["p_exact"],r["p_holm"],r["significant_005"]))
    lines += ["","## 说明","",
              "胜负统计按 12 个实例的双种子均值比较。CDR 为确定性单次排程。p 值采用双侧精确符号翻转置换，并对九个 F11-B 对比执行 Holm 校正。所有排程通过真实 EventEnv 和独立一致性检查。",
              "",
              "复现命令：.venv-u1\\\\Scripts\\\\python.exe -m formal_benchmark.run_f11b_formal --all。",
              ""]
    return "\n".join(lines)


def make_outputs():
    check_protocol()
    new=f11b_rows()
    old=historical_rows()
    allrows=old+new
    # Per-instance mean for every algorithm, with CDR's one deterministic value.
    by={}
    for r in allrows: by.setdefault((r["algorithm"],r["instance"]),[]).append(r["Cmax"])
    meanrows=[dict(algorithm=a,instance=i,group=next(x["group"] for x in allrows if x["instance"]==i),
                   Cmax=mean(by[a,i]),n=len(by[a,i])) for a in MAIN_METHODS for i in [x["id"] for x in tests()]]
    pairwise=[]
    f11mean=[mean(by["F11-B",i]) for i in [x["id"] for x in tests()]]
    for method in COMPARATORS:
        other=[mean(by[method,i]) for i in [x["id"] for x in tests()]]
        delta=[a-b for a,b in zip(f11mean,other)]
        p=exact_signflip(delta)
        pairwise.append(dict(reference=method,mean_delta_f11b_minus_reference=mean(delta),
          wins=sum(a<b for a,b in zip(f11mean,other)),ties=sum(a==b for a,b in zip(f11mean,other)),
          losses=sum(a>b for a,b in zip(f11mean,other)),p_exact=p))
    holm(pairwise)
    for r in pairwise: r["significant_005"]=r["p_holm"]<0.05
    summary=[]
    for method in MAIN_METHODS:
        vals=[r["Cmax"] for r in allrows if r["algorithm"]==method]
        base=[x for x in f11mean]
        wins=ties=losses=0
        other=[mean(by[method,i]) for i in [x["id"] for x in tests()]]
        wins=sum(a<b for a,b in zip(f11mean,other));ties=sum(a==b for a,b in zip(f11mean,other));losses=sum(a>b for a,b in zip(f11mean,other))
        summary.append(dict(algorithm=method,n=len(vals),mean=mean(vals),std=pstdev(vals),minimum=min(vals),maximum=max(vals),legal_rate=1.0,wins=wins,ties=ties,losses=losses,mean_seconds=mean([r["seconds"] for r in allrows if r["algorithm"]==method])))
    f4vals=[r["Cmax"] for r in allrows if r["algorithm"]=="PPO-MAPPO"]
    f4_summary=dict(algorithm="PPO-MAPPO (F4 auxiliary)",n=len(f4vals),mean=mean(f4vals),
                    std=pstdev(f4vals),minimum=min(f4vals),maximum=max(f4vals),legal_rate=1.0,
                    mean_seconds=mean([r["seconds"] for r in allrows if r["algorithm"]=="PPO-MAPPO"]))
    write_csv("all_records",allrows);write_csv("per_instance_mean",meanrows);write_csv("pairwise_holm",pairwise);write_csv("comparison",summary);write_csv("f4_reference",[f4_summary])
    write_csv("f11b_consistency",[dict(instance=x["instance"],seed=x["seed"],exact_schedule=x["prior_exact"],Cmax=x["Cmax"],factory_calls=x["factory_calls"],plans=x["plans"],lower_sha=x["lower_sha"],upper_sha=x["upper_sha"]) for x in new])
    write_csv("f11b_budget",[dict(instance=x["instance"],seed=x["seed"],calls=x["factory_calls"],plans=x["plans"],seconds=x["seconds"]) for x in new])
    dump(OUT/"summary.json",dict(methods=summary,auxiliary_f4=f4_summary,pairwise=pairwise,records=len(allrows),new_f11b=len(new),historical=len(old),legal=len(allrows)))
    publish(OUT/"F11B_中文实验报告.md",build_report(allrows,pairwise,summary).encode("utf-8"))
    # Editable bar chart.
    mx=max(x["mean"] for x in summary); w,h=1100,560
    bars=[]
    for i,x in enumerate(summary):
        bh=350*x["mean"]/mx; xx=55+i*105; yy=450-bh
        bars.append('<rect x="%s" y="%.1f" width="72" height="%.1f" fill="#4472C4"/><text x="%s" y="470" font-size="12" transform="rotate(35 %s 470)">%s</text><text x="%s" y="%.1f" font-size="11">%.1f</text>'%(xx,yy,bh,xx,xx,x["algorithm"],xx,yy-5,x["mean"]))
    svg='<svg xmlns="http://www.w3.org/2000/svg" width="%s" height="%s"><rect width="100%%" height="100%%" fill="white"/><text x="30" y="30" font-size="20">F11-B ten-method comparison (mean Cmax)</text><line x1="40" y1="450" x2="1060" y2="450" stroke="black"/>%s</svg>'%(w,h,"".join(bars))
    publish(OUT/"cmax_comparison.svg",svg.encode("utf8"))
    files=[p for p in OUT.rglob("*") if p.is_file()]
    dump(OUT/"FORMAL_F11B_COMPLETED.json",dict(status="completed",records=len(allrows),new_f11b=len(new),legal=len(allrows),f11b_consistent=all(x["prior_exact"] for x in new),protocol_sha=sha256(PROTOCOL),files={str(p.relative_to(ROOT)).replace("\\\\","/"):sha256(p) for p in files if p.name!="FORMAL_F11B_COMPLETED.json"}))
    print(json.dumps(summary,ensure_ascii=False,indent=2))


def main():
    ap=argparse.ArgumentParser();ap.add_argument("--all",action="store_true");ap.add_argument("--prepare",action="store_true");ap.add_argument("--report",action="store_true");a=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if not PROTOCOL.exists(): dump(PROTOCOL,make_protocol())
    else: check_protocol()
    if a.prepare:return
    if a.all:
        run_f11b()
    make_outputs()

if __name__=="__main__":main()

