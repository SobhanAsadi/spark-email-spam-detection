"""Cross-check aggregate output files after running the pipeline."""
import json, math
from pathlib import Path

def read(name):
    return json.loads(Path(name+".json").read_text())

split = read("split")
audit = read("audit")
assert len(split) == 4 and all(r["count"] > 0 for r in split)
assert {(r["test"], r["label"]) for r in split} == {(t,y) for t in (True,False) for y in (0,1)}
assert sum(audit["retained"].values()) == audit["unique_nonempty"]
for label, name in enumerate(["Ham","Spam"]):
    assert sum(r["count"] for r in split if r["label"] == label) == audit["retained"][name]
print("Class totals match the independent CSV audit.")
if Path("metrics.json").exists():
    actual = {r["label"]:r["count"] for r in split if r["test"]}
    scores = read("metrics")
    for model, m in scores.items():
        assert m["tn"] + m["fp"] == actual[0]
        assert m["tp"] + m["fn"] == actual[1]
        assert all(type(m[k]) is int and m[k] >= 0 for k in ("tn","fp","fn","tp"))
        assert math.isclose(m["precision"],m["tp"]/max(1,m["tp"]+m["fp"]))
        assert math.isclose(m["recall"],m["tp"]/actual[1])
        assert math.isclose(m["fpr"],m["fp"]/actual[0])
        assert math.isclose(m["f1"],2*m["tp"]/(2*m["tp"]+m["fp"]+m["fn"]))
        print(model, "verified", round(m["fpr"]*1000,2), "false positives per 1000 ham")
    assert set(scores) == {"NB","LR"}
else:
    print("Classifier metrics pending.")

def verify_benchmark():
    import csv, hashlib, random
    from benchmark import fingerprint

    group = [1, 2, 4, 8]
    info = read("results/system_info")
    integrity = read("results/integrity")
    assert integrity["before"] == integrity["after"] == fingerprint()
    assert info["order"] == random.Random(info["seed"]).sample(group, 4)
    assert info["masters"] == [f"local[{p}]" for p in info["order"]]
    assert info["warmups"] == 1 and info["repetitions"] == 3
    assert info["features"] == 32768 and info["driver_memory"] == "3g" and info["aqe"] is False
    assert info["partitions"] > 0 and info["tokens"] > 0
    files = sorted(Path("data/clean").glob("*.parquet"))
    hashes = b"".join(bytes.fromhex(integrity["after"][f.as_posix()]) for f in files)
    assert info["dataset_sha256"] == hashlib.sha256(hashes).hexdigest()
    assert info["bytes"] == sum(f.stat().st_size for f in files)
    n = sum(r["count"] for r in split)
    assert info["emails"] == n == 192112
    rows = read("results/benchmark_summary")
    with Path("results/benchmark_summary.csv").open(newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(rows) == len(csv_rows) == 4
    for p, summary, csv_row in zip(group, rows, csv_rows):
        r = read(f"bench{p}")
        assert r["threads"] == p and r["master"] == f"local[{p}]"
        for key in ("bytes","emails","dataset_sha256","features","driver_memory","aqe",
                    "partitions","java","spark","pyspark"):
            assert r[key] == info[key], (p,key)
        assert len(r["runs"]) == 3
        evidence = Path("results/spark_evidence")
        plan = (evidence/f"plan{p}.txt").read_text(encoding="utf-8")
        assert all(s in plan for s in ("FileScan parquet", "UDF(UDF(", "aggregate_metrics(Sum"))
        assert "InMemoryTableScan" not in plan
        stages = read(str(evidence/f"stages{p}"))
        scans = [s for s in stages if s["numTasks"] == r["partitions"]]
        assert len(scans) == 4
        if "inputRecords" in stages[0]:
            assert all(s["status"] == "COMPLETE" and s["numCompleteTasks"] == s["numTasks"]
                       and s["numFailedTasks"] == 0 for s in stages)
            assert all(s["inputRecords"] == n and s["inputBytes"] > 0 for s in scans)
            assert len({s["inputBytes"] for s in scans}) == 1
            if p == 1:
                bytes_read = scans[0]["inputBytes"]
            assert scans[0]["inputBytes"] == bytes_read
        jobs = set()
        for trial in [r["warmup"], *r["runs"]]:
            assert trial["success"] is True and trial["emails"] == n
            assert trial["tokens"] == info["tokens"] and type(trial["tokens"]) is int
            assert math.isfinite(trial["seconds"]) and trial["seconds"] > 0
            assert trial["jobs"] and jobs.isdisjoint(trial["jobs"])
            jobs.update(trial["jobs"])
        times = [trial["seconds"] for trial in r["runs"]]
        mean = sum(times)/3
        median = sorted(times)[1]
        assert median == r["median_seconds"]
        if p == 1:
            baseline = median
            assert summary["speedup"] == 1 and summary["efficiency_pct"] == 100
        expected = dict(threads=p, run1_s=times[0], run2_s=times[1], run3_s=times[2],
                        mean_s=mean, median_s=median, min_s=min(times), max_s=max(times),
                        stdev_s=math.sqrt(sum((x-mean)**2 for x in times)/2),
                        emails_per_s=n/median, speedup=baseline/median,
                        efficiency_pct=baseline/median/p*100, tokens=info["tokens"],
                        partitions=info["partitions"])
        assert expected.keys() == summary.keys() == csv_row.keys()
        for k, value in expected.items():
            assert math.isclose(value,summary[k],rel_tol=1e-12), (p,k)
            assert math.isclose(value,float(csv_row[k]),rel_tol=1e-12), (p,k)
        print(r["master"], "verified", n, "emails", info["tokens"], "tokens", info["partitions"], "partitions")
    print("All statistics, CSV, JSON and input hashes verified.")


if any(Path(f"bench{i}.json").exists() for i in [1,2,4,8]) or Path("results/integrity.json").exists():
    verify_benchmark()
else:
    print("Benchmark pending.")
