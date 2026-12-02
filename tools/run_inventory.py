"""Versioned inventory evidence for a locked GGUF, no weight upload."""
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
    p.add_argument("--tag",choices=["qwen3:0.6b-q8_0","qwen3:0.6b-fp16"],required=True)
    p.add_argument("--build",type=pathlib.Path,default=ROOT/"build")
    p.add_argument("--local",type=pathlib.Path)
    p.add_argument("--output-root",type=pathlib.Path,default=ROOT/"results-local")
    p.add_argument("--run-id")
    a=p.parse_args()
    if git("status","--porcelain","--untracked-files=normal"):p.error("dirty tree")
    binary=a.build.resolve()/"bin"/("gguf_inventory"+(".exe" if os.name=="nt" else ""))
    if not binary.is_file():p.error("inventory binary absent")
    run=a.run_id or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}",run):p.error("bad run-id")
    dest=a.output_root.resolve()/"model-inventory"/"r002"/run
    dest.mkdir(parents=True,exist_ok=False)
    lock=json.loads((ROOT/"references/lock.json").read_text())
    item=next(x for x in lock["models"] if x["tag"]==a.tag)
    write_json(dest/"manifest.json",{"schema":"lep.inventory-run.v1","run_id":run,"commit":git("rev-parse","HEAD"),
        "contract":"docs/research/gguf-reader-r002.md","model":item,"binary_sha256":sha(binary),
        "source_sha256":{s:sha(ROOT/s) for s in ("src/gguf.c","src/qwen_inventory.c","include/lep/gguf.h",
         "tools/gguf_inventory.c","tools/fetch_model.py","tools/run_inventory.py","references/lock.json")},
        "ci":{k:os.getenv(k) for k in ("GITHUB_RUN_ID","GITHUB_RUN_ATTEMPT","RUNNER_OS","ImageOS","ImageVersion")}})
    summary={"schema":"lep.inventory-summary.v1","run_id":run,"status":"incomplete"}
    code=1
    try:
        cmd=[sys.executable,str(ROOT/"tools/fetch_model.py"),"--tag",a.tag]
        if a.local:cmd+=["--local",str(a.local)]
        with (dest/"stderr.log").open("xb") as err:
            fetch=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=err,text=False,timeout=960)
            summary["fetch_exit"]=fetch.returncode
            if fetch.returncode:raise RuntimeError("locked model retrieval/hash verification failed")
            path=pathlib.Path(os.fsdecode(fetch.stdout).strip())
            summary["verified_model_sha256"]=sha(path)
            if summary["verified_model_sha256"]!=item["gguf_sha256"]:raise ValueError("model changed")
            with (dest/"inventory.json").open("xb") as out:
                proc=subprocess.run([str(binary),str(path),"--qwen06"],stdout=out,stderr=err,timeout=120)
            summary["inventory_exit"]=proc.returncode
        if proc.returncode:raise RuntimeError("inventory validation failed")
        inv=json.loads((dest/"inventory.json").read_text())
        if not inv["qwen06_validated"] or inv["tensor_count"]!=311:raise ValueError("wrong inventory")
        summary.update(status="completed",file_size=inv["file_size"],tensor_count=inv["tensor_count"],
                       parameter_count_derived=inv["parameter_count_derived"],
                       type_counts={str(t):sum(x["type"]==t for x in inv["tensors"]) for t in (0,1,8)},
                       inventory_sha256=sha(dest/"inventory.json"))
        code=0
    except Exception as e:summary["error"]=str(e)
    finally:
        write_json(dest/"summary.json",summary);print(json.dumps(summary),flush=True)
    return code
if __name__=="__main__":sys.exit(main())
