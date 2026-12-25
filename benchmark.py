r"""Run the Windows benchmark suite with .venv\Scripts\python benchmark.py."""
import csv
import hashlib
import json
import math
import platform
import random
import shutil
import statistics
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

OUT = Path("results")
EVIDENCE = OUT / "spark_evidence"
DATA = Path("data/clean")
THREADS = [1, 2, 4, 8]
SEED = 42


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def fingerprint():
    files = [Path(p) for p in ("data/spam_Emails_data.csv", "metrics.json", "audit.json", "split.json")]
    files += sorted(p for p in DATA.rglob("*") if p.is_file())
    result = {}
    for p in files:
        with p.open("rb") as f:
            result[p.as_posix()] = hashlib.file_digest(f, "sha256").hexdigest()
    return result


def backup(paths):
    base = Path("artifacts") / datetime.now().strftime("benchmark-backup-%Y%m%d-%H%M%S-%f")
    for p in paths:
        if p.exists():
            (base / p).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, base / p)


def measure(spark, p, tok, tf):
    from pyspark.ml.stat import Summarizer
    from pyspark.sql import functions as F
    from urllib.request import build_opener, ProxyHandler
    import pyspark

    sc = spark.sparkContext
    jvm = sc._jvm
    dest = Path(f"bench{p}.json")
    plan = EVIDENCE / f"plan{p}.txt"
    stages = EVIDENCE / f"stages{p}.json"
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    backup([dest, plan, stages])
    Path("artifacts/benchmark.pid").write_text(str(jvm.java.lang.ProcessHandle.current().pid()))
    n = sum(r["count"] for r in load("split.json"))
    df = spark.read.parquet(str(DATA))
    parts = df.rdd.getNumPartitions()
    assert p in THREADS and sc.master == f"local[{p}]" and sc.defaultParallelism == p
    assert not df.is_cached and spark.conf.get("spark.sql.adaptive.enabled") == "false"
    assert sc.getConf().get("spark.driver.memory") == "3g"
    files = sorted(DATA.glob("*.parquet"))
    assert sorted(x.split("/")[-1] for x in df.inputFiles()) == [x.name for x in files]
    digest = hashlib.sha256()
    for file in files:
        with file.open("rb") as f:
            digest.update(hashlib.file_digest(f, "sha256").digest())
    trials = []
    for i in range(4):
        sc.setJobGroup(f"trial-{i}", "Warm-up" if not i else f"Measurement {i}")
        start = time.perf_counter()
        query = tf.transform(tok.transform(df)).select(
            Summarizer.sum(F.col("tf")).alias("vector_sum"), F.count("*").alias("emails"))
        row = query.collect()[0]
        tokens = float(row.vector_sum.sum())
        elapsed = time.perf_counter() - start
        assert row.emails == n and len(row.vector_sum) == 32768
        assert tokens.is_integer() and tokens > 0 and math.isfinite(elapsed) and elapsed > 0
        assert not trials or tokens == trials[0]["tokens"]
        jobs = sorted(sc.statusTracker().getJobIdsForGroup(f"trial-{i}"))
        assert jobs and all(sc.statusTracker().getJobInfo(j).status == "SUCCEEDED" for j in jobs)
        trials.append(dict(seconds=elapsed, tokens=int(tokens), emails=row.emails, jobs=jobs, success=True))
        print(sc.master, i, trials[-1], flush=True)
    physical = query._jdf.queryExecution().executedPlan().toString()
    # Hadoop can print file:/... with literal spaces instead of an escaped file URI.
    for location in (DATA.resolve().as_uri(), "file:/" + DATA.resolve().as_posix().lstrip("/")):
        physical = physical.replace(location, DATA.as_posix())
    plan.write_text(physical, encoding="utf-8")
    # Read only aggregate counters after timing, while this short-lived UI is still live.
    try:
        url = sc.uiWebUrl + "/api/v1/applications/" + sc.applicationId + "/stages"
        with build_opener(ProxyHandler({})).open(url, timeout=5) as response:
            stats = json.load(response)
        keys = "stageId attemptId status numTasks numCompleteTasks numFailedTasks inputBytes inputRecords executorRunTime jvmGcTime shuffleReadBytes shuffleWriteBytes".split()
        dump(stages, [{k:r.get(k) for k in keys} for r in stats])
    except OSError:
        dump(stages, [dict(stageId=s, numTasks=sc.statusTracker().getStageInfo(s).numTasks)
                      for t in trials for j in t["jobs"] for s in sc.statusTracker().getJobInfo(j).stageIds])
    dump(dest, dict(threads=p, master=sc.master, partitions=parts, dataset_sha256=digest.hexdigest(),
                    bytes=sum(f.stat().st_size for f in files), emails=n, features=tf.getNumFeatures(),
                    driver_memory=sc.getConf().get("spark.driver.memory"), aqe=False,
                    java=jvm.java.lang.System.getProperty("java.runtime.version"), spark=spark.version,
                    pyspark=pyspark.__version__, warmup=trials[0], runs=trials[1:],
                    median_seconds=statistics.median(t["seconds"] for t in trials[1:])))


def powershell(cmd):
    return subprocess.check_output(["powershell.exe", "-NoProfile", "-Command", cmd], text=True)


def suite():
    order = random.Random(SEED).sample(THREADS, len(THREADS))
    OUT.mkdir(exist_ok=True)
    backup([Path(f"bench{p}.json") for p in THREADS] + list(OUT.glob("benchmark_summary.*"))
           + [OUT/"system_info.json", OUT/"integrity.json"] + list(EVIDENCE.glob("*.*")))
    before = fingerprint()
    dump(OUT/"integrity.json", {"before":before})
    info = json.loads(powershell("""
    $c=Get-CimInstance Win32_Processor
    $o=Get-CimInstance Win32_OperatingSystem
    [pscustomobject]@{cpu=$c.Name;physical_cores=$c.NumberOfCores;logical_processors=$c.NumberOfLogicalProcessors;
    ram_bytes=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory;free_kib=$o.FreePhysicalMemory;
    os=$o.Caption+' '+$o.Version} | ConvertTo-Json"""))
    info.update(started=datetime.now().astimezone().isoformat(), order=order, seed=SEED,
                python=platform.python_version(), warmups=1, repetitions=3)
    print(info, flush=True)
    results = {}
    for p in order:
        subprocess.run([sys.executable, "run.py", "bench", str(p)], check=True)
        pid = int(Path("artifacts/benchmark.pid").read_text())
        powershell(f"if (Get-Process -Id {pid} -ErrorAction SilentlyContinue) {{ Wait-Process -Id {pid} -Timeout 45 -ErrorAction Stop }}")
        time.sleep(5)
        r = results[p] = load(f"bench{p}.json")
        for key in ("partitions","dataset_sha256","bytes","emails","features","driver_memory","aqe","java","spark","pyspark"):
            assert r[key] == info.setdefault(key, r[key])
        assert r["warmup"]["tokens"] == info.setdefault("tokens", r["warmup"]["tokens"])
    after = fingerprint()
    assert before == after
    dump(OUT/"integrity.json", dict(before=before, after=after))
    info.update(masters=[results[p]["master"] for p in order], finished=datetime.now().astimezone().isoformat())
    dump(OUT/"system_info.json", info)
    summarize(results)


def summarize(results):
    rows = []
    for p in THREADS:
        r = results[p]
        times = [t["seconds"] for t in r["runs"]]
        median = statistics.median(times)
        speed = results[1]["median_seconds"] / median
        rows.append(dict(threads=p, run1_s=times[0], run2_s=times[1], run3_s=times[2],
                    mean_s=statistics.mean(times), median_s=median, min_s=min(times), max_s=max(times),
                    stdev_s=statistics.stdev(times), emails_per_s=r["emails"]/median, speedup=speed,
                    efficiency_pct=100*speed/p, tokens=r["runs"][0]["tokens"], partitions=r["partitions"]))
    dump(OUT/"benchmark_summary.json", rows)
    with (OUT/"benchmark_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    suite()
