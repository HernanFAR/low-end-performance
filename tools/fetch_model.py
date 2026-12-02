"""Retrieve only locked public Ollama blobs, verify content before returning a path."""
import argparse
import json
import os
import pathlib
import subprocess
import tempfile
import sys
from run_benchmark import ROOT, sha

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--tag",choices=["qwen3:0.6b-q8_0","qwen3:0.6b-fp16"],required=True)
    p.add_argument("--local",type=pathlib.Path,help="verify an existing file without copying")
    p.add_argument("--cache",type=pathlib.Path,default=ROOT/".cache/models")
    a=p.parse_args()
    lock=json.loads((ROOT/"references/lock.json").read_text())
    item=next(x for x in lock["models"] if x["tag"]==a.tag)
    digest=item["gguf_sha256"]
    def verify(path):
        if sha(path)!=digest: raise ValueError("GGUF SHA-256 mismatch")
    if a.local:
        path=a.local.resolve(strict=True);verify(path);print(path);return
    a.cache.mkdir(parents=True,exist_ok=True)
    dest=a.cache.resolve()/(digest+".gguf")
    if dest.exists():verify(dest);print(dest);return
    fd,tmp=tempfile.mkstemp(prefix=digest+"-",suffix=".part",dir=a.cache)
    os.close(fd);tmp=pathlib.Path(tmp)
    try:
        url="https://registry.ollama.ai/v2/library/qwen3/blobs/sha256:"+digest
        subprocess.run(["curl","--fail","--location","--silent","--show-error","--retry","2",
                        "--proto","=https","--proto-redir","=https","--max-time","900",
                        "--output",str(tmp),url],check=True)
        verify(tmp)
        try: os.link(tmp,dest)
        except FileExistsError: verify(dest)
        print(dest)
    finally: tmp.unlink(missing_ok=True)
if __name__=="__main__":
    try: main()
    except Exception as e: print(str(e),file=sys.stderr);sys.exit(1)
