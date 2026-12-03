"""Paired whole-model Qwen V0002 AVX2 vs candidate V0003 F16C; protocol r003."""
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
MODES=("avx2","avx2_f16c")
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--build",type=pathlib.Path,default=ROOT/"build")
    p.add_argument("--local",type=pathlib.Path)
    p.add_argument("--output-root",type=pathlib.Path,default=ROOT/"results-local")
    p.add_argument("--run-id")
    a=p.parse_args()
    if git("status","--porcelain","--untracked-files=normal"):p.error("dirty source tree")
    binary=a.build.resolve()/"bin"/("qwen_forward_pair_v3"+(".exe" if os.name=="nt" else ""))
    if not binary.is_file():p.error("missing candidate binary")
    rid=a.run_id or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}",rid):p.error("unsafe run ID")
    dest=a.output_root.resolve()/"qwen-paired"/"r003"/rid
    dest.mkdir(parents=True,exist_ok=False)
    model=next(x for x in json.loads((ROOT/"references/lock.json").read_text())["models"] if x["tag"]=="qwen3:0.6b-q8_0")
    paths=("src/qwen06.c","src/matvec_avx2.c","src/matvec_f16c.c","src/cpu_features.c",
        "src/transformer.c","src/q8_quant.c","include/lep/qwen06.h",
        "include/lep/matvec_f16c.h","benchmarks/qwen-forward/r003/paired.c",
        "benchmarks/qwen-forward/r001/tokens.h","tools/run_forward_pair_v3.py",
        "references/lock.json")
    config=[s for s in (a.build.resolve()/"CMakeCache.txt").read_text().splitlines() if re.match(r"(?:CMAKE_(?:C|CXX)_COMPILER|CMAKE_(?:C|CXX)_FLAGS|CMAKE_BUILD_TYPE|GGML_)",s)]
    write_json(dest/"manifest.json",{
        "schema":"lep.qwen-paired-run.v2","run_id":rid,"created_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
        "commit":git("rev-parse","HEAD"),"model":model,"token_ids":TOKENS,
        "variants":{"avx2":"V0002","avx2_f16c":"V0003-candidate"},
        "bench_revision":"r003","parent_bench_revision":"r002",
        "pairs":5,"warmup_pairs":1,"order":"AB,BA,AB,BA,AB; identical hardware and model",
        "context":128,"threads":1,"binary_sha256":sha(binary),
        "source_sha256":{path:sha(ROOT/path) for path in paths},
        "build_config":config,"platform":platform.platform(),"cpu":cpu(),"logical_cpus":os.cpu_count(),
        "physical_reference":False,
        "ci":{k:os.getenv(k) for k in ("GITHUB_RUN_ID","GITHUB_RUN_ATTEMPT","RUNNER_OS","ImageOS","ImageVersion")},
        "acceptance":"Identical complete logits for every token; >=4/5 favorable pairs and median AVX2/F16C speedup >=1.05. Independent repetition needed for confirmed CI improvement."
    })
    summary={"schema":"lep.qwen-paired-summary.v2","run_id":rid,"status":"incomplete"}
    rc=1
    try:
        command=[sys.executable,str(ROOT/"tools/fetch_model.py"),"--tag",model["tag"]]
        if a.local:command+=["--local",str(a.local)]
        with (dest/"stderr.log").open("xb") as err:
            fetched=subprocess.run(command,stdout=subprocess.PIPE,stderr=err,timeout=960)
            summary["fetch_exit"]=fetched.returncode
            if fetched.returncode:raise RuntimeError("model fetch failure")
            gguf=pathlib.Path(os.fsdecode(fetched.stdout).strip())
            summary["model_sha256"]=sha(gguf)
            if summary["model_sha256"]!=model["gguf_sha256"]:raise ValueError("GGUF hash mismatch")
            with (dest/"samples.jsonl").open("xb") as output:
                native=subprocess.run([str(binary),str(gguf)],stdout=output,stderr=err,timeout=600)
        summary["exit_code"]=native.returncode
        summary["samples_sha256"]=sha(dest/"samples.jsonl")
        samples=[json.loads(s) for s in (dest/"samples.jsonl").read_text().splitlines()]
        if native.returncode or len(samples)!=60:raise RuntimeError("candidate run incomplete or numerical mismatch")
        pairs=[]
        for pair in range(5):
            grouped={}
            for mode in MODES:
                rows=[x for x in samples if x.get("pair")==pair and x.get("mode")==mode]
                if len(rows)!=6 or [r.get("position") for r in rows]!=list(range(6)) or [r.get("token") for r in rows]!=TOKENS:raise ValueError("bad per-token identity")
                if any(r.get("kind")!="sample" or not math.isfinite(r["seconds"]) or r["seconds"]<=0 or
                       not math.isfinite(r["checksum"]) or not re.fullmatch("[0-9a-f]{16}",r["logits_fnv64"]) for r in rows):
                    raise ValueError("bad benchmark measurements")
                grouped[mode]=rows
            for i in range(6):
                if (grouped["avx2"][i]["logits_fnv64"]!=grouped["avx2_f16c"][i]["logits_fnv64"] or
                    grouped["avx2"][i]["checksum"]!=grouped["avx2_f16c"][i]["checksum"]):
                    raise ValueError("logit identity mismatch")
            base=sum(x["seconds"] for x in grouped["avx2"])
            candidate=sum(x["seconds"] for x in grouped["avx2_f16c"])
            pairs.append({"pair":pair,"avx2_seconds":base,"avx2_f16c_seconds":candidate,
                          "speedup":base/candidate,"candidate_faster":candidate<base})
        median=statistics.median(p["speedup"] for p in pairs)
        faster=sum(p["candidate_faster"] for p in pairs)
        summary.update({"pairs":pairs,"median_paired_speedup":median,
                        "favorable_pairs":faster,"logits_equal":True,
                        "median_seconds_per_sequence":{
                             mode:statistics.median(p[mode+"_seconds"] for p in pairs) for mode in MODES}})
        summary["accepted"]=faster>=4 and median>=1.05
        summary["status"]="completed-accepted" if summary["accepted"] else "completed-negative"
        rc=0
    except Exception as e:
        summary["error"]=str(e)
    finally:
        if (dest/"samples.jsonl").is_file() and "samples_sha256" not in summary:summary["samples_sha256"]=sha(dest/"samples.jsonl")
        write_json(dest/"summary.json",summary)
        print(json.dumps(summary,allow_nan=False),flush=True)
    return rc
if __name__=="__main__":sys.exit(main())
