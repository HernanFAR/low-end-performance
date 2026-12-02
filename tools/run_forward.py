"""Locked real-model scalar timing and llama.cpp layer/logit differential."""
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
TOKENS=[151644,872,198,9707,0,151645]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--kind",choices=["bench","diff"],required=True)
    p.add_argument("--build",type=pathlib.Path,required=True)
    p.add_argument("--upstream",type=pathlib.Path)
    p.add_argument("--local",type=pathlib.Path)
    p.add_argument("--output-root",type=pathlib.Path,default=ROOT/"results-local")
    p.add_argument("--run-id")
    a=p.parse_args()
    if git("status","--porcelain","--untracked-files=normal"):p.error("dirty tree")
    build=a.build.resolve()
    binary=build/"bin"/(("qwen_forward_bench" if a.kind=="bench" else "qwen_forward_diff")+(".exe" if os.name=="nt" else ""))
    if not binary.is_file():p.error("binary missing")
    lock=json.loads((ROOT/"references/lock.json").read_text())
    model=next(x for x in lock["models"] if x["tag"]=="qwen3:0.6b-q8_0")
    upstream=None
    if a.kind=="diff":
        if not a.upstream:p.error("upstream required")
        upstream=subprocess.check_output(["git","-C",str(a.upstream.resolve()),"rev-parse","HEAD"],text=True).strip()
        if upstream!=lock["ollama"]["llama_cpp"]["commit"] or subprocess.check_output(["git","-C",str(a.upstream.resolve()),"status","--porcelain"],text=True).strip():p.error("upstream revision/cleanliness")
    run=a.run_id or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}",run):p.error("bad run-id")
    dest=a.output_root.resolve()/("qwen-forward" if a.kind=="bench" else "qwen-differential")/"r001"/run
    dest.mkdir(parents=True,exist_ok=False)
    paths=["src/qwen06.c","src/transformer.c","src/q8_quant.c","src/q8_scalar.c","src/gguf.c","src/qwen_inventory.c",
        "include/lep/qwen06.h","include/lep/transformer.h","benchmarks/qwen-forward/r001/tokens.h",
        "benchmarks/qwen-forward/r001/"+("bench.c" if a.kind=="bench" else "diff.c"),"docs/research/qwen-forward-r001.md","tools/run_forward.py","references/lock.json"]
    config=[x for x in (build/"CMakeCache.txt").read_text().splitlines() if re.match(r"(?:GGML_|LLAMA_BUILD_|CMAKE_(?:C|CXX)_COMPILER|CMAKE_(?:C|CXX)_FLAGS|CMAKE_BUILD_TYPE|BUILD_SHARED_LIBS)",x)]
    write_json(dest/"manifest.json",{"schema":"lep.qwen-forward-run.v1","run_id":run,"kind":a.kind,
        "commit":git("rev-parse","HEAD"),"upstream_commit":upstream,"model":model,"token_ids":TOKENS,"context":128,"threads":1,
        "binary_sha256":sha(binary),"source_sha256":{s:sha(ROOT/s) for s in paths},"build_config":config,
        "platform":platform.platform(),"cpu":cpu(),"logical_cpus":os.cpu_count(),"physical_reference":False,
        "ci":{k:os.getenv(k) for k in ("GITHUB_RUN_ID","GITHUB_RUN_ATTEMPT","RUNNER_OS","ImageOS","ImageVersion")}})
    summary={"schema":"lep.qwen-forward-summary.v1","run_id":run,"kind":a.kind,"status":"incomplete"}
    code=1
    try:
        cmd=[sys.executable,str(ROOT/"tools/fetch_model.py"),"--tag",model["tag"]]
        if a.local:cmd+=["--local",str(a.local)]
        with (dest/"stderr.log").open("xb") as err:
            f=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=err,timeout=960)
            summary["fetch_exit"]=f.returncode
            if f.returncode:raise RuntimeError("fetch failed")
            path=pathlib.Path(os.fsdecode(f.stdout).strip())
            summary["verified_model_sha256"]=sha(path)
            if summary["verified_model_sha256"]!=model["gguf_sha256"]:raise ValueError("model changed")
            with (dest/"samples.jsonl").open("xb") as out:
                r=subprocess.run([str(binary),str(path)],stdout=out,stderr=err,timeout=600)
            summary["exit_code"]=r.returncode
        samples=[json.loads(x) for x in (dest/"samples.jsonl").read_text().splitlines()]
        summary["samples_sha256"]=sha(dest/"samples.jsonl")
        if a.kind=="bench":
            if r.returncode or len(samples)!=18:raise ValueError("bench incomplete")
            groups=[]
            for pos,token in enumerate(TOKENS):
                g=[s for s in samples if s["position"]==pos]
                if sorted(x["sample"] for x in g)!=[0,1,2] or any(x["token"]!=token or not math.isfinite(x["seconds"]) or x["seconds"]<=0 or not math.isfinite(x["checksum"]) for x in g) or len({x["checksum"] for x in g})!=1:
                    raise ValueError("bench sample contract")
                groups.append({"position":pos,"token":token,"median_seconds":statistics.median(x["seconds"] for x in g),"checksum":g[0]["checksum"]})
            summary["groups"]=groups
            summary["median_sequence_seconds"]=statistics.median(sum(x["seconds"] for x in samples if x["sample"]==i) for i in range(3))
        else:
            hidden=[x for x in samples if x["kind"]=="hidden"];logits=[x for x in samples if x["kind"]=="logits"];gate=[x for x in samples if x["kind"]=="gate"]
            summary["hidden_records"]=len(hidden);summary["logit_records"]=len(logits)
            if hidden:summary["max_hidden_relative_l2"]=max(x["relative_l2"] for x in hidden)
            if logits:summary["logits"]=logits
            if len(hidden)!=174 or {(x["position"],x["layer"]) for x in hidden}!={(p,l) for p in range(6) for l in range(29)} or len(logits)!=6 or [x["token"] for x in logits]!=TOKENS or len(gate)!=1:
                raise ValueError("differential incomplete")
            computed=all(x["relative_l2"]<=.03 for x in hidden) and all(x["rmse"]<=.15 and x["max_abs"]<=.75 and x["top1_equal"] and x["top10_overlap"]>=8 for x in logits)
            summary["diagnostic_gate"]=computed
            if computed!=gate[0]["pass"]:raise ValueError("gate disagreement")
            if not computed:
                summary["status"]="diagnostic-gate-failed"
                raise ValueError("predeclared diagnostic gate failed")
            if r.returncode:raise ValueError("nonzero differential exit")
        summary["status"]="completed";code=0
    except Exception as e:summary["error"]=str(e)
    finally:
        write_json(dest/"summary.json",summary);print(json.dumps(summary),flush=True)
    return code
if __name__=="__main__":sys.exit(main())
