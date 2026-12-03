"""Matched Qwen layer-0 stage diagnostic r002. Independent from historical gate r001."""
import argparse,datetime as dt,json,math,os,pathlib,platform,re,subprocess,sys,uuid
from run_benchmark import ROOT,sha,git,write_json,cpu
TOKENS=[151644,872]
STAGES=["attn_norm","Vcur","Qcur_normed","Kcur_normed","Qcur","Kcur",
        "ffn_inp","ffn_norm","ffn_out","l_out"]
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--build",type=pathlib.Path,required=True)
    p.add_argument("--upstream",type=pathlib.Path,required=True)
    p.add_argument("--output-root",type=pathlib.Path,default=ROOT/"results-local")
    p.add_argument("--run-id")
    a=p.parse_args()
    if git("status","--porcelain","--untracked-files=normal"):p.error("dirty source")
    upstream=a.upstream.resolve()
    revision=subprocess.check_output(["git","-C",str(upstream),"rev-parse","HEAD"],text=True).strip()
    lock=json.loads((ROOT/"references/lock.json").read_text())
    if (revision!=lock["ollama"]["llama_cpp"]["commit"] or
        subprocess.check_output(["git","-C",str(upstream),"status","--porcelain"],text=True).strip()):
        p.error("unlocked upstream")
    model=next(x for x in lock["models"] if x["tag"]=="qwen3:0.6b-q8_0")
    binary=a.build.resolve()/"bin"/("qwen_stage_diff"+(".exe" if os.name=="nt" else ""))
    if not binary.is_file():p.error("missing stage executable")
    rid=a.run_id or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}",rid):p.error("bad run ID")
    dest=a.output_root.resolve()/"qwen-stage-diff"/"r002"/rid
    dest.mkdir(parents=True,exist_ok=False)
    sources=("src/qwen06.c","src/transformer.c","src/q8_quant.c",
       "include/lep/qwen06.h","benchmarks/qwen-forward/r002/stage_diff.c",
       "benchmarks/qwen-forward/r002/CMakeLists.txt","tools/run_stage_diff.py",
       "references/lock.json")
    config=[s for s in (a.build.resolve()/"CMakeCache.txt").read_text().splitlines()
            if re.match(r"(?:GGML_|LLAMA_BUILD_|CMAKE_(?:C|CXX)_COMPILER|CMAKE_(?:C|CXX)_FLAGS|CMAKE_BUILD_TYPE|BUILD_SHARED_LIBS)",s)]
    write_json(dest/"manifest.json",{
      "schema":"lep.qwen-stage-diff-run.v1","run_id":rid,
      "created_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
      "commit":git("rev-parse","HEAD"),"upstream_commit":revision,"model":model,
      "positions":[0,1],"token_ids":TOKENS,"layer":0,"stages":STAGES,
      "context":128,"threads":1,"oracle":"pinned llama.cpp b12734 callback tensors",
      "binary_sha256":sha(binary),"source_sha256":{f:sha(ROOT/f) for f in sources},
      "build_config":config,"platform":platform.platform(),"cpu":cpu(),
      "physical_reference":False,"diagnostic_only":True,
      "ci":{k:os.getenv(k) for k in ("GITHUB_RUN_ID","GITHUB_RUN_ATTEMPT","RUNNER_OS","ImageOS","ImageVersion")}
    })
    summary={"schema":"lep.qwen-stage-diff-summary.v1","run_id":rid,"status":"incomplete"}
    rc=1
    try:
        with (dest/"stderr.log").open("xb") as err:
            fetch=subprocess.run([sys.executable,str(ROOT/"tools/fetch_model.py"),"--tag",model["tag"]],
                                 stdout=subprocess.PIPE,stderr=err,timeout=960)
            summary["fetch_exit"]=fetch.returncode
            if fetch.returncode:raise RuntimeError("model fetch failed")
            gguf=pathlib.Path(os.fsdecode(fetch.stdout).strip())
            summary["model_sha256"]=sha(gguf)
            if summary["model_sha256"]!=model["gguf_sha256"]:raise ValueError("model SHA mismatch")
            with (dest/"samples.jsonl").open("xb") as samples:
                run=subprocess.run([str(binary),str(gguf)],stdout=samples,stderr=err,timeout=600)
            summary["exit_code"]=run.returncode
        results=[json.loads(s) for s in (dest/"samples.jsonl").read_text().splitlines()]
        summary["samples_sha256"]=sha(dest/"samples.jsonl")
        if run.returncode or len(results)!=20:raise RuntimeError("incomplete stage capture; see stderr")
        for pos in range(2):
            records=[x for x in results if x.get("position")==pos]
            if ([x.get("stage") for x in records]!=STAGES or
                any(x.get("token")!=TOKENS[pos] or x.get("layer")!=0 or
                   not math.isfinite(x["rmse"]) or not math.isfinite(x["relative_l2"]) for x in records)):
                raise ValueError("stage shape/identity mismatch")
        summary["results"]=results
        summary["first_bitwise_difference"]={
            str(pos):next((x["stage"] for x in results if x["position"]==pos and x["bitwise_different"]>0),None)
            for pos in range(2)}
        summary["first_relative_l2_over_1e_3"]={
            str(pos):next((x["stage"] for x in results if x["position"]==pos and x["relative_l2"]>1e-3),None)
            for pos in range(2)}
        summary["status"]="completed-diagnostic"
        rc=0
    except Exception as e:summary["error"]=str(e)
    finally:
        if (dest/"samples.jsonl").is_file() and "samples_sha256" not in summary:summary["samples_sha256"]=sha(dest/"samples.jsonl")
        write_json(dest/"summary.json",summary)
        print(json.dumps(summary,allow_nan=False),flush=True)
    return rc
if __name__=="__main__":sys.exit(main())
