"""Record direct GGML and full llama-bench references; no inference arithmetic in Python."""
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
    p.add_argument("--kind",choices=["dot","model"],required=True)
    p.add_argument("--build",type=pathlib.Path,required=True)
    p.add_argument("--upstream",type=pathlib.Path,required=True)
    p.add_argument("--output-root",type=pathlib.Path,default=ROOT/"results-local")
    p.add_argument("--run-id")
    p.add_argument("--local",type=pathlib.Path)
    a=p.parse_args()
    if git("status","--porcelain","--untracked-files=normal"):p.error("dirty tree")
    upstream=a.upstream.resolve();build=a.build.resolve()
    rev=subprocess.check_output(["git","-C",str(upstream),"rev-parse","HEAD"],text=True).strip()
    lock=json.loads((ROOT/"references/lock.json").read_text())
    if rev!=lock["ollama"]["llama_cpp"]["commit"]:p.error("upstream commit mismatch")
    if subprocess.check_output(["git","-C",str(upstream),"status","--porcelain","--untracked-files=normal"],text=True).strip():p.error("dirty upstream")
    binary=build/"bin"/("ggml_q8_reference" if a.kind=="dot" else "llama-bench")
    if not binary.is_file():p.error("missing binary: "+str(binary))
    run=a.run_id or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}",run):p.error("bad run-id")
    dest=a.output_root.resolve()/("ggml-reference" if a.kind=="dot" else "llama-reference")/"r001"/run
    dest.mkdir(parents=True,exist_ok=False)
    model=next(x for x in lock["models"] if x["tag"]=="qwen3:0.6b-q8_0")
    cache=(build/"CMakeCache.txt").read_text().splitlines()
    flags=[x for x in cache if re.match(r"(?:GGML_|LLAMA_BUILD_|LLAMA_OPENSSL|CMAKE_(?:C|CXX)_COMPILER|CMAKE_(?:C|CXX)_FLAGS|CMAKE_BUILD_TYPE|BUILD_SHARED_LIBS)",x)]
    write_json(dest/"manifest.json",{"schema":"lep.upstream-run.v1","run_id":run,"kind":a.kind,"commit":git("rev-parse","HEAD"),
        "upstream_commit":rev,"upstream_tag":"b12734","benchmark":"benchmarks/q8-dot/r003/README.md",
        "binary_sha256":sha(binary),"model":model if a.kind=="model" else None,"build_config":flags,
        "platform":platform.platform(),"cpu":cpu(),"logical_cpus":os.cpu_count(),
        "affinity":sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
        "physical_reference":False,"ci":{k:os.getenv(k) for k in ("GITHUB_RUN_ID","GITHUB_RUN_ATTEMPT","RUNNER_OS","ImageOS","ImageVersion")}})
    summary={"schema":"lep.upstream-summary.v1","run_id":run,"kind":a.kind,"status":"incomplete"}
    code=1
    try:
        with (dest/"stderr.log").open("xb") as err:
            if a.kind=="dot":
                with (dest/"samples.jsonl").open("xb") as out:
                    r=subprocess.run([str(binary)],stdout=out,stderr=err,timeout=180)
                summary["exit_code"]=r.returncode
                if r.returncode:raise RuntimeError("dot reference failed")
                samples=[json.loads(l) for l in (dest/"samples.jsonl").read_text().splitlines()]
                q=[x for x in samples if x["kind"]=="quantization"]
                edges=[x for x in samples if x["kind"]=="edge_summary"]
                diffs=[x for x in samples if x["kind"]=="differential"]
                times=[x for x in samples if x["kind"]=="timing"]
                if len(q)!=1 or q[0]["blocks"]!=1024 or q[0]["scalar_ref_block_mismatches"] or len(edges)!=1 or len(diffs)!=3 or len(times)!=81:
                    raise ValueError("reference sample contract")
                summary["quantization"]=q[0];summary["edge_summary"]=edges[0];summary["differential"]=diffs
                groups=[]
                for n in (1024,2048,3072):
                    g=[x for x in times if x["dimension"]==n]
                    if len(g)!=27 or len({x["fixture_fnv64"] for x in g})!=1:raise ValueError("fixture contract")
                    ratios=[];all_ns={k:[] for k in ("v0001","v0002","ggml-b12734")}
                    for i in range(9):
                        trip=[x for x in g if x["triplet"]==i]
                        m={x["variant"]:x for x in trip}
                        if len(trip)!=3 or set(m)!=set(all_ns):raise ValueError("triplet contract")
                        for k,name in enumerate(all_ns):
                            x=m[name]
                            if x["order"]!=(k-i)%3 or x["dots"]!=4096 or x["weight_bytes"]!=512*8*(n//32)*34 or not math.isfinite(x["checksum"]) or not math.isfinite(x["seconds"]) or x["seconds"]<=0:
                                raise ValueError("timing contract")
                            all_ns[name].append(x["seconds"]*1e9/4096)
                        ratios.append(m["ggml-b12734"]["seconds"]/m["v0002"]["seconds"])
                    for name in all_ns:
                        if len({x["checksum"] for x in g if x["variant"]==name})!=1:raise ValueError("unstable checksum")
                    groups.append({"dimension":n,"median_ns_per_dot":{k:statistics.median(v) for k,v in all_ns.items()},"ggml_over_v0002_speed_ratio":statistics.median(ratios)})
                summary["groups"]=groups
                summary["samples_sha256"]=sha(dest/"samples.jsonl")
            else:
                cmd=[sys.executable,str(ROOT/"tools/fetch_model.py"),"--tag",model["tag"]]
                if a.local:cmd+=["--local",str(a.local)]
                f=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=err,timeout=960)
                summary["fetch_exit"]=f.returncode
                if f.returncode:raise RuntimeError("model fetch failed")
                path=pathlib.Path(os.fsdecode(f.stdout).strip())
                summary["verified_model_sha256"]=sha(path)
                if summary["verified_model_sha256"]!=model["gguf_sha256"]:raise ValueError("model mismatch")
                args=["-m",str(path),"-p","128,512","-n","64","-t","1,2,4","-ngl","0","-r","3","-b","512","-ub","128","-ctk","f16","-ctv","f16","-fa","off","--repack","1","-o","json"]
                summary["arguments"]=["<locked-model>" if x==str(path) else x for x in args]
                with (dest/"samples.jsonl").open("xb") as out:
                    r=subprocess.run([str(binary),*args],stdout=out,stderr=err,timeout=600)
                summary["exit_code"]=r.returncode
                if r.returncode:raise RuntimeError("llama-bench failed")
                samples=json.loads((dest/"samples.jsonl").read_text())
                if len(samples)!=9:raise ValueError("expected 9 tests")
                cases={(x["n_threads"],x["n_prompt"],x["n_gen"]) for x in samples}
                if cases!={(t,p,g) for t in (1,2,4) for p,g in ((128,0),(512,0),(0,64))}:raise ValueError("unexpected test matrix")
                summary["groups"]=[{k:x.get(k) for k in ("n_threads","n_prompt","n_gen","avg_ts","stddev_ts","samples_ts")} for x in samples]
                summary["samples_sha256"]=sha(dest/"samples.jsonl")
        summary["status"]="completed";code=0
    except Exception as e:summary["error"]=str(e)
    finally:
        write_json(dest/"summary.json",summary);print(json.dumps(summary),flush=True)
    return code
if __name__=="__main__":sys.exit(main())
