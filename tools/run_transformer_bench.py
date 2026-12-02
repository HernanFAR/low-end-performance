"""Capture scalar operator reference timing evidence, not optimized candidate."""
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
from run_benchmark import ROOT,sha,git,write_json,cpu

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--build",type=pathlib.Path,default=ROOT/"build")
    p.add_argument("--output-root",type=pathlib.Path,default=ROOT/"results-local")
    p.add_argument("--run-id")
    a=p.parse_args()
    if git("status","--porcelain","--untracked-files=normal"):p.error("dirty tree")
    build=a.build.resolve()
    binary=build/"bin"/("transformer_reference_bench"+(".exe" if os.name=="nt" else ""))
    config=build/"build-config-Release.txt"
    if not binary.is_file() or not config.is_file():p.error("build missing")
    run=a.run_id or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}",run):p.error("bad run-id")
    dest=a.output_root.resolve()/"transformer-reference"/"r001"/run
    dest.mkdir(parents=True,exist_ok=False)
    paths=["src/transformer.c","src/q8_quant.c","src/q8_scalar.c","src/fixture.c","include/lep/transformer.h",
        "include/lep/q8_quant.h","include/lep/q8.h","include/lep/fixture.h","tests/test_transformer.c","CMakeLists.txt",
        "benchmarks/transformer/r001/bench.c","docs/research/scalar-transformer-r001.md","tools/run_transformer_bench.py"]
    write_json(dest/"manifest.json",{"schema":"lep.transformer-bench.v1","run_id":run,"commit":git("rev-parse","HEAD"),
        "benchmark":"docs/research/scalar-transformer-r001.md","binary_sha256":sha(binary),"source_sha256":{s:sha(ROOT/s) for s in paths},
        "platform":platform.platform(),"cpu":cpu(),"logical_cpus":os.cpu_count(),"build_config":config.read_text(),"threads":1,
        "affinity":sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
        "seed":"0x76dd381b","warmup_calls":2,"samples":5,"physical_reference":False,
        "ci":{k:os.getenv(k) for k in ("GITHUB_RUN_ID","GITHUB_RUN_ATTEMPT","RUNNER_OS","ImageOS","ImageVersion")}})
    summary={"schema":"lep.transformer-summary.v1","run_id":run,"status":"incomplete"}
    code=1
    try:
        with (dest/"samples.jsonl").open("xb") as out,(dest/"stderr.log").open("xb") as err:
            r=subprocess.run([str(binary)],stdout=out,stderr=err,timeout=180)
        summary["exit_code"]=r.returncode
        if r.returncode:raise RuntimeError("reference benchmark failed")
        ss=[json.loads(x) for x in (dest/"samples.jsonl").read_text().splitlines()]
        expected={"matvec-q8-512x1024":64,"rmsnorm-1024":2048,"rope-neox-128":1024,"softmax-512":2048,"swiglu-3072":512,"gqa-128":4,"gqa-512":2}
        if len(ss)!=35 or {x["operator"] for x in ss}!=set(expected):raise ValueError("operator matrix")
        summary["groups"]=[]
        for name,count in expected.items():
            g=[x for x in ss if x["operator"]==name]
            if sorted(x["sample"] for x in g)!=list(range(5)) or len({x["checksum"] for x in g})!=1 or any(x["iterations"]!=count or
                not math.isfinite(x["checksum"]) or not math.isfinite(x["seconds"]) or x["seconds"]<=0 for x in g):raise ValueError("sample contract")
            ns=[x["seconds"]*1e9/count for x in g]
            summary["groups"].append({"operator":name,"median_ns":statistics.median(ns),"min_ns":min(ns),"max_ns":max(ns),"checksum":g[0]["checksum"]})
        summary["samples_sha256"]=sha(dest/"samples.jsonl")
        summary["status"]="completed";code=0
    except Exception as e:summary["error"]=str(e)
    finally:
        write_json(dest/"summary.json",summary);print(json.dumps(summary),flush=True)
    return code
if __name__=="__main__":sys.exit(main())
