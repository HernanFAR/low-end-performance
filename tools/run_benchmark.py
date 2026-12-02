"""Orchestration only: calculation and timing occur in the C executable."""
import argparse
import datetime as dt
import hashlib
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

ROOT = pathlib.Path(__file__).resolve().parents[1]

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True).strip()

def write_json(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")

def cpu():
    if sys.platform.startswith("linux"):
        fields = {}
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if ":" in line:
                k, v = map(str.strip, line.split(":", 1))
                if k in ("model name", "flags", "cpu family", "model", "stepping") and k not in fields:
                    fields[k] = v
        return fields
    if os.name == "nt":
        cmd = "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | ConvertTo-Json -Compress"
        try:
            return json.loads(subprocess.check_output(["powershell", "-NoProfile", "-Command", cmd], text=True, timeout=15))
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    return {"processor": platform.processor()}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--build", type=pathlib.Path, default=ROOT/"build")
    p.add_argument("--variant", choices=["v0001"], required=True)
    p.add_argument("--output-root", type=pathlib.Path, default=ROOT/"results-local")
    p.add_argument("--run-id")
    p.add_argument("--allow-dirty", action="store_true")
    a = p.parse_args()
    build = a.build.resolve()
    binary = build/"bin"/("q8_dot_"+a.variant+(".exe" if os.name=="nt" else ""))
    if not binary.is_file():
        p.error(f"missing binary: {binary}")
    dirty = bool(git("status", "--porcelain", "--untracked-files=normal"))
    if dirty and not a.allow_dirty:
        p.error("working tree dirty; commit sources or explicitly mark exploratory run")
    config = build/"build-config-Release.txt"
    if not config.is_file():
        p.error("Release build configuration not found")
    run_id = a.run_id or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid.uuid4().hex
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,159}", run_id):
        p.error("unsafe run-id")
    dest = a.output_root.resolve()/"q8-dot"/a.variant/run_id
    dest.mkdir(parents=True, exist_ok=False)
    print("EVIDENCE_DIR="+str(dest), flush=True)
    source_files = ["src/q8_scalar.c", "src/fixture.c", "include/lep/q8.h", "include/lep/fixture.h",
                    "benchmarks/q8-dot/r001/bench.c", "benchmarks/q8-dot/r001/README.md",
                    "tests/test_q8.c", "CMakeLists.txt", "tools/run_benchmark.py",
                    "experiments/q8-dot/variants/v0001/manifest.json"]
    manifest = {
        "schema":"lep.run.v1", "experiment":"q8-dot", "variant":a.variant, "variant_parent":None,
        "benchmark_revision":"r001", "oracle_revision":"r001", "run_id":run_id,
        "created_utc":dt.datetime.now(dt.timezone.utc).isoformat(), "commit":git("rev-parse","HEAD"),
        "dirty":dirty, "binary_sha256":sha(binary), "source_sha256":{s:sha(ROOT/s) for s in source_files},
        "build_config":config.read_text(), "platform":platform.platform(), "machine":platform.machine(),
        "cpu":cpu(), "logical_cpus":os.cpu_count(), "backend":"scalar C",
        "threads":1, "affinity":sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,
        "warmup":2, "samples_per_dimension":9, "seed":"0x8159a4d3 XOR dimension",
        "model":"synthetic q8_0 blocks, no weights", "context":None, "physical_reference":False,
        "ci":{k:os.getenv(k) for k in ("GITHUB_RUN_ID","GITHUB_RUN_ATTEMPT","GITHUB_JOB","RUNNER_OS","RUNNER_ARCH","ImageOS","ImageVersion")},
        "limitations":["hot synthetic rows, not full model", "temperature/power/background load not controlled", "no physical DRAM counters"]
    }
    write_json(dest/"manifest.json", manifest)
    summary = {"schema":"lep.summary.v1","run_id":run_id,"status":"incomplete","groups":[]}
    code = 1
    try:
        with (dest/"samples.jsonl").open("xb") as out, (dest/"stderr.log").open("xb") as err:
            result = subprocess.run([str(binary)], stdout=out, stderr=err, timeout=120)
        summary["exit_code"] = result.returncode
        if result.returncode:
            raise RuntimeError(f"benchmark returned {result.returncode}")
        samples = [json.loads(line) for line in (dest/"samples.jsonl").read_text().splitlines()]
        if len(samples) != 27:
            raise ValueError(f"expected 27 samples, got {len(samples)}")
        for n in (1024,2048,3072):
            g = [s for s in samples if s["dimension"]==n]
            if sorted(s["sample"] for s in g)!=list(range(9)):
                raise ValueError(f"invalid sample identities for {n}")
            if any(s["rows"]!=512 or s["passes"]!=8 or s["dots"]!=4096 or
                   s["weight_bytes"]!=512*8*(n//32)*34 or
                   not math.isfinite(s["checksum"]) or not math.isfinite(s["seconds"]) or s["seconds"]<=0 for s in g):
                raise ValueError(f"invalid sample for {n}")
            if len({s["checksum"] for s in g})!=1 or len({s["fixture_fnv64"] for s in g})!=1:
                raise ValueError(f"unstable fixture/checksum for {n}")
            ns = [s["seconds"]*1e9/s["dots"] for s in g]
            summary["groups"].append({"dimension":n,"samples":len(g),"median_ns_per_dot":statistics.median(ns),
                 "min_ns_per_dot":min(ns),"max_ns_per_dot":max(ns),"fixture_fnv64":g[0]["fixture_fnv64"],
                 "checksum":g[0]["checksum"]})
        summary["status"]="completed"
        code=0
    except Exception as e:
        summary["error"]=str(e)
    finally:
        if (dest/"samples.jsonl").is_file():
            summary["samples_sha256"]=sha(dest/"samples.jsonl")
        write_json(dest/"summary.json",summary)
        print(json.dumps(summary, allow_nan=False), flush=True)
    return code

if __name__=="__main__":
    sys.exit(main())
