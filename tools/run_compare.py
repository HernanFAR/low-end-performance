"""Paired evidence capture; no timing or neural arithmetic in Python."""
import argparse
import datetime as dt
import json
import math
import os
import pathlib
import platform
import re
import statistics
import subprocess
import sys
import uuid
from run_benchmark import ROOT, sha, git, write_json, cpu

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--build",type=pathlib.Path,default=ROOT/"build")
    p.add_argument("--output-root",type=pathlib.Path,default=ROOT/"results-local")
    p.add_argument("--run-id")
    a=p.parse_args()
    if git("status","--porcelain","--untracked-files=normal"):
        p.error("dirty tree")
    binary=a.build.resolve()/"bin"/("q8_dot_compare"+(".exe" if os.name=="nt" else ""))
    config=a.build.resolve()/"build-config-Release.txt"
    avxconfig=a.build.resolve()/"avx2-config-Release.txt"
    if not all(x.is_file() for x in (binary,config,avxconfig)):
        p.error("missing Release AVX2 comparison build")
    run=a.run_id or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}",run):
        p.error("invalid run-id")
    dest=a.output_root.resolve()/"q8-dot"/"comparisons"/"r002"/run
    dest.mkdir(parents=True,exist_ok=False)
    paths=["src/q8_scalar.c","src/q8_avx2.c","src/cpu_features.c","src/fixture.c","include/lep/q8.h",
           "include/lep/q8_avx2.h","include/lep/fixture.h","tests/test_avx2.c","tests/test_q8.c",
           "benchmarks/q8-dot/r002/README.md","benchmarks/q8-dot/r002/compare.c","CMakeLists.txt",
           "tools/run_compare.py","tools/run_benchmark.py","experiments/q8-dot/variants/v0001/manifest.json",
           "experiments/q8-dot/variants/v0002/manifest.json"]
    write_json(dest/"manifest.json",{
        "schema":"lep.paired-run.v1","run_id":run,"experiment":"q8-dot","benchmark_revision":"r002",
        "variants":["v0001","v0002"],"parents":{"v0002":["v0001"]},"oracle_revision":"r001",
        "commit":git("rev-parse","HEAD"),"dirty":False,"binary_sha256":sha(binary),
        "source_sha256":{s:sha(ROOT/s) for s in paths},"build_config":config.read_text(),
        "avx2_config":avxconfig.read_text(),"platform":platform.platform(),"machine":platform.machine(),
        "cpu":cpu(),"logical_cpus":os.cpu_count(),"threads":1,
        "affinity":sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
        "warmup_per_variant":2,"pairs_per_dimension":9,"order":"AB/BA alternating",
        "physical_reference":False,"model":"synthetic q8_0, no real weights",
        "ci":{k:os.getenv(k) for k in ("GITHUB_RUN_ID","GITHUB_RUN_ATTEMPT","GITHUB_JOB","RUNNER_OS","ImageOS","ImageVersion")},
        "limitations":["hot synthetic rows","uncontrolled runner power and background load","no DRAM measurement"]
    })
    summary={"schema":"lep.paired-summary.v1","run_id":run,"status":"incomplete","groups":[]}
    code=1
    try:
        with (dest/"samples.jsonl").open("xb") as out,(dest/"stderr.log").open("xb") as err:
            r=subprocess.run([str(binary)],stdout=out,stderr=err,timeout=120)
        summary["exit_code"]=r.returncode
        if r.returncode==77:
            summary["status"]="unsupported-isa"
            code=0
        else:
            if r.returncode: raise RuntimeError(f"compare exit {r.returncode}")
            s=[json.loads(x) for x in (dest/"samples.jsonl").read_text().splitlines()]
            if len(s)!=54: raise ValueError("expected 54 samples")
            expected_hash={1024:"5009e3fce41bde3e",2048:"4e7b0711cf3969e3",3072:"f968651ece8b8e69"}
            for n in (1024,2048,3072):
                ratios=[]; values=[]
                g=[x for x in s if x["dimension"]==n]
                if len(g)!=18: raise ValueError("wrong dimension count")
                for i in range(9):
                    pair=[x for x in g if x["pair"]==i]
                    if len(pair)!=2 or {x["variant"] for x in pair}!={"v0001","v0002"}:
                        raise ValueError("invalid pair")
                    m={x["variant"]:x for x in pair}
                    if m["v0001"]["order"]!=i%2 or m["v0002"]["order"]!=1-i%2:
                        raise ValueError("wrong order")
                    if any(x["fixture_fnv64"]!=expected_hash[n] or x["dots"]!=4096 or
                           x["weight_bytes"]!=512*8*(n//32)*34 or not math.isfinite(x["checksum"]) or
                           not math.isfinite(x["seconds"]) or x["seconds"]<=0 for x in pair):
                        raise ValueError("invalid fixture or sample")
                    if pair[0]["checksum"]!=pair[1]["checksum"]: raise ValueError("different checksums")
                    values.append(pair[0]["checksum"])
                    ratios.append(m["v0001"]["seconds"]/m["v0002"]["seconds"])
                if len(set(values))!=1: raise ValueError("unstable checksum")
                med=statistics.median(ratios);wins=sum(x>1 for x in ratios)
                summary["groups"].append({"dimension":n,"speedup_ratios":ratios,"median_speedup":med,
                    "wins":wins,"pairs":9,"passes_runner_gate":med>1.05 and wins>=8,"checksum":values[0]})
            summary["status"]="completed"
            summary["passes_runner_gate"]=all(x["passes_runner_gate"] for x in summary["groups"])
            code=0
    except Exception as e:
        summary["error"]=str(e)
    finally:
        if (dest/"samples.jsonl").is_file(): summary["samples_sha256"]=sha(dest/"samples.jsonl")
        write_json(dest/"summary.json",summary)
        print(json.dumps(summary,allow_nan=False),flush=True)
    return code
if __name__=="__main__":
    sys.exit(main())
