"""D01: verify exact model, collect small aggregate/per-tensor statistics, preserve run."""
import argparse
import datetime as dt
import json
import os
import pathlib
import re
import subprocess
import sys
import uuid
from run_benchmark import ROOT,sha,git,write_json

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--build",type=pathlib.Path,default=ROOT/"build")
    p.add_argument("--local",type=pathlib.Path)
    p.add_argument("--output-root",type=pathlib.Path,default=ROOT/"results-local")
    p.add_argument("--run-id")
    a=p.parse_args()
    if git("status","--porcelain","--untracked-files=normal"):p.error("dirty tree")
    binary=a.build.resolve()/"bin"/("q8_distribution"+(".exe" if os.name=="nt" else ""))
    if not binary.is_file():p.error("distribution binary absent")
    run=a.run_id or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}",run):p.error("bad run-id")
    dest=a.output_root.resolve()/"q8-distribution"/"r001"/run
    dest.mkdir(parents=True,exist_ok=False)
    model=next(x for x in json.loads((ROOT/"references/lock.json").read_text())["models"] if x["tag"]=="qwen3:0.6b-q8_0")
    paths=("src/q8_stats.c","src/q8_scalar.c","src/gguf.c","src/qwen_inventory.c","include/lep/q8_stats.h",
           "include/lep/q8.h","include/lep/gguf.h","tools/q8_distribution.c","tools/run_distribution.py",
           "tools/fetch_model.py","references/lock.json","tests/test_q8_stats.c","docs/research/q8-distribution-r001.md","CMakeLists.txt")
    write_json(dest/"manifest.json",{"schema":"lep.distribution-run.v1","run_id":run,"commit":git("rev-parse","HEAD"),
        "model":model,"contract":"docs/research/q8-distribution-r001.md","binary_sha256":sha(binary),
        "source_sha256":{s:sha(ROOT/s) for s in paths},"ci":{k:os.getenv(k) for k in ("GITHUB_RUN_ID","GITHUB_RUN_ATTEMPT","RUNNER_OS","ImageOS","ImageVersion")}})
    summary={"schema":"lep.distribution-summary.v1","run_id":run,"status":"incomplete"}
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
            with (dest/"distribution.json").open("xb") as out:
                r=subprocess.run([str(binary),str(path)],stdout=out,stderr=err,timeout=300)
            summary["scan_exit"]=r.returncode
        if r.returncode:raise RuntimeError("distribution scan failed")
        d=json.loads((dest/"distribution.json").read_text())
        s=d["aggregate"];ts=d["tensors"];n=s["blocks"]
        if len(ts)!=170 or len({t["name"] for t in ts})!=170 or d["q8_tensor_count"]!=170 or \
           n!=sum(t["stats"]["blocks"] for t in ts) or n*34!=d["q8_bytes"] or sum(s["code_hist"])!=n*32 or \
           sum(s["scale_exponents"])!=n or not all(sum(h)==n*(8>>i) for i,h in enumerate(s["width_hist"])):
            raise ValueError("aggregate invariant")
        for key in ("zero_codes","minus128","zero_scales","nonfinite_scales","zero_blocks"):
            if s[key]!=sum(t["stats"][key] for t in ts):raise ValueError("per-tensor sum mismatch: "+key)
        summary.update(status="completed",distribution_sha256=sha(dest/"distribution.json"),
            q8_bytes=d["q8_bytes"],q8_values=n*32,blocks=n,minus128=s["minus128"],zero_codes=s["zero_codes"],
            zero_scales=s["zero_scales"],nonfinite_scales=s["nonfinite_scales"],zero_blocks=s["zero_blocks"],
            code_entropy=s["code_entropy"],scale_entropy=s["scale_entropy"],
            packed_bytes_estimates=[(b+7)//8 for b in s["packed_bits"]],
            embedding_output_compared_bytes=d["embedding_output_compared_bytes"],
            embedding_output_different_bytes=d["embedding_output_different_bytes"])
        code=0
    except Exception as e:summary["error"]=str(e)
    finally:
        write_json(dest/"summary.json",summary);print(json.dumps(summary),flush=True)
    return code
if __name__=="__main__":sys.exit(main())
