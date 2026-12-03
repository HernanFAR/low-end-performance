"""Qwen profiling r001. Paired instrumented/uninstrumented V0002, append-only evidence."""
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
TOKENS=[151644,872,198,9707,0,151645]
STAGES=["embedding","attention_norm","attn_q","attn_k","attn_v","qk_norms",
        "rope","kv_append","gqa","attn_output","attn_residual","ffn_norm",
        "ffn_gate","ffn_up","swiglu","ffn_down","ffn_residual","final_norm","lm_head"]
def valid_seconds(v):
    return isinstance(v,(float,int)) and math.isfinite(v) and v>=0
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--build",type=pathlib.Path,default=ROOT/"build")
    p.add_argument("--local",type=pathlib.Path)
    p.add_argument("--output-root",type=pathlib.Path,default=ROOT/"results-local")
    p.add_argument("--run-id")
    a=p.parse_args()
    if git("status","--porcelain","--untracked-files=normal"):p.error("dirty source tree")
    binary=a.build.resolve()/"bin"/("qwen_forward_profile"+(".exe" if os.name=="nt" else ""))
    if not binary.is_file():p.error("missing profiling binary")
    rid=a.run_id or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}",rid):p.error("unsafe run ID")
    dest=a.output_root.resolve()/"qwen-profile"/"r001"/rid
    dest.mkdir(parents=True,exist_ok=False)
    from run_forward_pair import TOKENS as prior_tokens
    if prior_tokens!=TOKENS:raise ValueError("benchmark workload changed without revision")
    model=next(m for m in json.loads((ROOT/"references/lock.json").read_text())["models"]
               if m["tag"]=="qwen3:0.6b-q8_0")
    sources=("src/qwen06.c","src/transformer.c","src/matvec_avx2.c","src/q8_avx2.c",
             "include/lep/qwen_profile.h","benchmarks/qwen-profile/r001/profile.c",
             "benchmarks/qwen-forward/r001/tokens.h","tools/run_forward_profile.py",
             "tools/run_forward_pair.py","references/lock.json")
    config=[s for s in (a.build.resolve()/"CMakeCache.txt").read_text().splitlines()
            if re.match(r"(?:CMAKE_(?:C|CXX)_COMPILER|CMAKE_(?:C|CXX)_FLAGS|CMAKE_BUILD_TYPE|GGML_)",s)]
    write_json(dest/"manifest.json",{
      "schema":"lep.qwen-profile-run.v1","run_id":rid,
      "created_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
      "commit":git("rev-parse","HEAD"),"model":model,"token_ids":TOKENS,
      "backend":"V0002 AVX2 Q8","contrast":"opt-in stage timers vs no timers",
      "warmup_pairs":1,"pairs":5,"order":"AB,BA,AB,BA,AB",
      "context":128,"threads":1,"stages":STAGES,"time_unit":"seconds",
      "binary_sha256":sha(binary),"source_sha256":{f:sha(ROOT/f) for f in sources},
      "build_config":config,"platform":platform.platform(),"cpu":cpu(),"logical_cpus":os.cpu_count(),
      "physical_reference":False,
      "ci":{k:os.getenv(k) for k in ("GITHUB_RUN_ID","GITHUB_RUN_ATTEMPT","RUNNER_OS","ImageOS","ImageVersion")},
      "gates":{"correctness":"same full-logit fingerprint and checksum each pair/token",
               "overhead":"median profiled/plain <=1.05; otherwise diagnostic only"}
    })
    summary={"schema":"lep.qwen-profile-summary.v1","run_id":rid,"status":"incomplete"}
    rc=1
    try:
        cmd=[sys.executable,str(ROOT/"tools/fetch_model.py"),"--tag",model["tag"]]
        if a.local:cmd+=["--local",str(a.local)]
        with (dest/"stderr.log").open("xb") as err:
            fetched=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=err,timeout=960)
            summary["fetch_exit"]=fetched.returncode
            if fetched.returncode:raise RuntimeError("model fetch failed")
            gguf=pathlib.Path(os.fsdecode(fetched.stdout).strip())
            summary["model_sha256"]=sha(gguf)
            if summary["model_sha256"]!=model["gguf_sha256"]:raise ValueError("model hash mismatch")
            raw=dest/"capture.tmp"
            with raw.open("xb") as output:
                native=subprocess.run([str(binary),str(gguf)],stdout=output,stderr=err,timeout=600)
            summary["exit_code"]=native.returncode
        records=[json.loads(line) for line in raw.read_text().splitlines()]
        samples=[r for r in records if r.get("kind")=="sample"]
        layers=[r for r in records if r.get("kind")=="layer"]
        if len(samples)!=60 or len(layers)!=140 or len(records)!=200:
            raise ValueError("expected 60 token records and 140 layer records")
        with (dest/"samples.jsonl").open("xb") as output:
            output.write(("".join(json.dumps(s,separators=(",",":"),allow_nan=False)+"\n" for s in samples)).encode())
        with (dest/"layers.jsonl").open("xb") as output:
            output.write(("".join(json.dumps(s,separators=(",",":"),allow_nan=False)+"\n" for s in layers)).encode())
        raw.unlink()
        summary["samples_sha256"]=sha(dest/"samples.jsonl")
        summary["layers_sha256"]=sha(dest/"layers.jsonl")
        if native.returncode:raise RuntimeError("profile native execution failed")
        pairs=[]
        total_stages=[0.0]*len(STAGES)
        for pair in range(5):
            grouped={}
            for mode in ("plain","profiled"):
                group=[r for r in samples if r.get("pair")==pair and r.get("mode")==mode]
                if len(group)!=6 or [r.get("position") for r in group]!=list(range(6)) or [r.get("token") for r in group]!=TOKENS:
                    raise ValueError("bad sample identities")
                if any(not valid_seconds(r.get("seconds")) or r["seconds"]<=0 or
                       not isinstance(r.get("checksum"),(float,int)) or not math.isfinite(r["checksum"]) for r in group):
                    # checksum can be negative: validate separately below.
                    raise ValueError("invalid elapsed or checksum")
                grouped[mode]=group
            for pos in range(6):
                x=grouped["plain"][pos];y=grouped["profiled"][pos]
                if x["logits_fnv64"]!=y["logits_fnv64"] or x["checksum"]!=y["checksum"]:
                    raise ValueError("profiling altered logits")
                stage=y.get("stages",[])
                if len(stage)!=len(STAGES) or any(not valid_seconds(t) for t in stage):
                    raise ValueError("invalid stage duration")
                if not valid_seconds(y.get("internal_seconds")):
                    raise ValueError("invalid internal time")
                if sum(stage)>y["internal_seconds"]*1.02 or y["internal_seconds"]>y["seconds"]*1.02:
                    raise ValueError("stage accounting exceeds elapsed time")
                for i,v in enumerate(stage):total_stages[i]+=v
            members=[r for r in layers if r.get("pair")==pair]
            if sorted(r.get("layer") for r in members)!=list(range(28)):
                raise ValueError("missing per-layer profiling")
            for r in members:
                stage=r.get("stages",[])
                if len(stage)!=len(STAGES) or any(not valid_seconds(v) for v in stage):
                    raise ValueError("invalid per-layer profile")
            for k in range(len(STAGES)):
                if k in (0,17,18):continue
                from_layers=sum(r["stages"][k] for r in members)
                from_steps=sum(r["stages"][k] for r in grouped["profiled"])
                if abs(from_layers-from_steps)>max(1e-6,abs(from_steps)*1e-5):
                    raise ValueError("stage/layer accounting mismatch")
            plain_seconds=sum(r["seconds"] for r in grouped["plain"])
            prof_seconds=sum(r["seconds"] for r in grouped["profiled"])
            pairs.append({"pair":pair,"plain_seconds":plain_seconds,
                          "profiled_seconds":prof_seconds,"overhead_ratio":prof_seconds/plain_seconds})
        ratios=[x["overhead_ratio"] for x in pairs]
        wall=sum(x["profiled_seconds"] for x in pairs)
        ranked=sorted(({"stage":label,"seconds":v,"share_of_profiled_wall":v/wall}
                       for label,v in zip(STAGES,total_stages)),key=lambda r:-r["seconds"])
        median=statistics.median(ratios)
        summary.update({"pairs":pairs,"median_overhead_ratio":median,
            "overhead_gate_pass":median<=1.05,"logits_equal":True,
            "stages":STAGES,"stage_ranking":ranked,
            "total_profiled_wall_seconds":wall,
            "total_accounted_stage_seconds":sum(total_stages),
            "accounted_fraction":sum(total_stages)/wall})
        summary["status"]="completed" if median<=1.05 else "exploratory-high-overhead"
        rc=0
    except Exception as exc:
        summary["error"]=str(exc)
    finally:
        for file,key in (("samples.jsonl","samples_sha256"),("layers.jsonl","layers_sha256")):
            if (dest/file).is_file() and key not in summary:summary[key]=sha(dest/file)
        write_json(dest/"summary.json",summary)
        print(json.dumps(summary,allow_nan=False),flush=True)
    return rc
if __name__=="__main__":sys.exit(main())
