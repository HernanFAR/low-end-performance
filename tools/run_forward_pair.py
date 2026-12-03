"""Versioned paired scalar/AVX2 whole-model Qwen benchmark. Never overwrites runs."""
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
MODES=("scalar","avx2")
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--build",type=pathlib.Path,default=ROOT/"build")
    parser.add_argument("--local",type=pathlib.Path)
    parser.add_argument("--output-root",type=pathlib.Path,default=ROOT/"results-local")
    parser.add_argument("--run-id")
    a=parser.parse_args()
    if git("status","--porcelain","--untracked-files=normal"):parser.error("dirty source tree")
    binary=a.build.resolve()/"bin"/("qwen_forward_pair"+(".exe" if os.name=="nt" else ""))
    if not binary.is_file():parser.error("binary missing")
    rid=a.run_id or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}",rid):parser.error("unsafe run id")
    dest=a.output_root.resolve()/"qwen-paired"/"r002"/rid
    dest.mkdir(parents=True,exist_ok=False)
    sources=("src/qwen06.c","src/matvec_avx2.c","src/q8_avx2.c","src/q8_scalar.c",
      "src/transformer.c","src/q8_quant.c","include/lep/qwen06.h",
      "include/lep/matvec_avx2.h","benchmarks/qwen-forward/r002/paired.c",
      "benchmarks/qwen-forward/r001/tokens.h","tools/run_forward_pair.py","references/lock.json")
    model=next(x for x in json.loads((ROOT/"references/lock.json").read_text())["models"] if x["tag"]=="qwen3:0.6b-q8_0")
    config=[x for x in (a.build.resolve()/"CMakeCache.txt").read_text().splitlines()
            if re.match(r"(?:CMAKE_(?:C|CXX)_COMPILER|CMAKE_(?:C|CXX)_FLAGS|CMAKE_BUILD_TYPE|GGML_)",x)]
    write_json(dest/"manifest.json",{
       "schema":"lep.qwen-paired-run.v1","run_id":rid,"created_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
       "commit":git("rev-parse","HEAD"),"model":model,"token_ids":TOKENS,"context":128,
       "variants":{"scalar":"V0001","avx2":"V0002"},"pairs":5,"warmup_pairs":1,
       "order":"AB, BA, AB, BA, AB; same model and thread",
       "binary_sha256":sha(binary),"source_sha256":{p:sha(ROOT/p) for p in sources},
       "build_config":config,"platform":platform.platform(),"cpu":cpu(),"logical_cpus":os.cpu_count(),
       "physical_reference":False,
       "ci":{k:os.getenv(k) for k in ("GITHUB_RUN_ID","GITHUB_RUN_ATTEMPT","RUNNER_OS","ImageOS","ImageVersion")},
       "acceptance":"Exact equality of all 151936 logits each step; at least 4/5 sequence pairs faster for AVX2 and median paired speedup >=1.05; no physical claim."
    })
    summary={"schema":"lep.qwen-paired-summary.v1","run_id":rid,"status":"incomplete"}
    exit_code=1
    try:
        command=[sys.executable,str(ROOT/"tools/fetch_model.py"),"--tag",model["tag"]]
        if a.local:command+=["--local",str(a.local)]
        with (dest/"stderr.log").open("xb") as err:
            fetched=subprocess.run(command,stdout=subprocess.PIPE,stderr=err,timeout=960)
            summary["fetch_exit"]=fetched.returncode
            if fetched.returncode:raise RuntimeError("model fetch failed")
            path=pathlib.Path(os.fsdecode(fetched.stdout).strip())
            summary["model_sha256"]=sha(path)
            if summary["model_sha256"]!=model["gguf_sha256"]:raise ValueError("wrong model bytes")
            with (dest/"samples.jsonl").open("xb") as out:
                process=subprocess.run([str(binary),str(path)],stdout=out,stderr=err,timeout=600)
        summary["exit_code"]=process.returncode
        samples=[json.loads(line) for line in (dest/"samples.jsonl").read_text().splitlines()]
        summary["samples_sha256"]=sha(dest/"samples.jsonl")
        if process.returncode or len(samples)!=60:raise RuntimeError("benchmark incomplete or logits mismatch")
        result={}
        for pair in range(5):
            group={}
            for mode in MODES:
                g=[s for s in samples if s.get("pair")==pair and s.get("mode")==mode]
                if len(g)!=6 or [s["position"] for s in g]!=list(range(6)) or [s["token"] for s in g]!=TOKENS:raise ValueError("invalid sample identity")
                if any(s.get("kind")!="sample" or not math.isfinite(s["seconds"]) or s["seconds"]<=0 or
                       not math.isfinite(s["checksum"]) or not re.fullmatch("[0-9a-f]{16}",s["logits_fnv64"]) for s in g):
                    raise ValueError("invalid sample fields")
                group[mode]=g
            for pos in range(6):
                if group["scalar"][pos]["logits_fnv64"]!=group["avx2"][pos]["logits_fnv64"] or group["scalar"][pos]["checksum"]!=group["avx2"][pos]["checksum"]:raise ValueError("bitwise/logit checksum mismatch")
            seq={mode:sum(s["seconds"] for s in group[mode]) for mode in MODES}
            result[pair]={"scalar_seconds":seq["scalar"],"avx2_seconds":seq["avx2"],"speedup":seq["scalar"]/seq["avx2"],"avx2_faster":seq["avx2"]<seq["scalar"]}
        ratios=[v["speedup"] for v in result.values()]
        faster=sum(v["avx2_faster"] for v in result.values())
        summary.update({"pairs":result,"favorable_pairs":faster,"median_paired_speedup":statistics.median(ratios),
           "bitwise_logits_equal":True,"median_seconds_per_sequence":{
              mode:statistics.median(result[pair][mode+"_seconds"] for pair in range(5)) for mode in MODES}})
        summary["accepted"]=faster>=4 and summary["median_paired_speedup"]>=1.05
        summary["status"]="completed" if summary["accepted"] else "measured-not-accepted"
        exit_code=0 if summary["accepted"] else 4
    except Exception as err:
        summary["error"]=str(err)
    finally:
        if (dest/"samples.jsonl").is_file() and "samples_sha256" not in summary:
            summary["samples_sha256"]=sha(dest/"samples.jsonl")
        write_json(dest/"summary.json",summary)
        print(json.dumps(summary,allow_nan=False),flush=True)
    return exit_code
if __name__=="__main__":sys.exit(main())
