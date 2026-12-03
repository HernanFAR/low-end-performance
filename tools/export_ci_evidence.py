"""Read-only transport for small, public, non-sensitive benchmark evidence.

Emit one base64 record per exact file. Connector-side archival verifies Git blob SHA
and never overwrites a result path. Artifact ZIPs remain additional evidence.
"""
import argparse
import base64
import hashlib
import json
import pathlib
import re
import sys
import zipfile

SAFE=re.compile(r"(?:q8-dot/(?:v[0-9]{4}/|comparisons/r[0-9]{3}/)|model-inventory/r[0-9]{3}/|ggml-reference/r[0-9]{3}/|llama-reference/r[0-9]{3}/|transformer-reference/r[0-9]{3}/|qwen-forward/r[0-9]{3}/|qwen-differential/r[0-9]{3}/|qwen-paired/r[0-9]{3}/|qwen-profile/r[0-9]{3}/)[A-Za-z0-9][A-Za-z0-9._-]{0,159}/(?:manifest\.json|samples\.jsonl|layers\.jsonl|summary\.json|inventory\.json|stderr\.log)\Z")
MAX_FILE=65536
MAX_TOTAL=1048576

def emit(name,data):
    if not SAFE.fullmatch(name):
        raise ValueError("unexpected path: "+name)
    if len(data)>MAX_FILE: raise ValueError("oversized evidence file")
    print("LEP_EVIDENCE "+json.dumps({"path":"results/"+name,"size":len(data),
          "sha256":hashlib.sha256(data).hexdigest(),
          "git_blob_sha1":hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest(),
          "base64":base64.b64encode(data).decode()},separators=(",",":")),flush=True)

def main():
    p=argparse.ArgumentParser()
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument("--root",type=pathlib.Path)
    source.add_argument("--zip",type=pathlib.Path)
    p.add_argument("--expected-sha256")
    a=p.parse_args()
    total=0
    if a.zip:
        archive=a.zip.read_bytes()
        if not a.expected_sha256 or hashlib.sha256(archive).hexdigest()!=a.expected_sha256:
            raise ValueError("archive digest mismatch")
        with zipfile.ZipFile(a.zip) as z:
            seen=set()
            for item in z.infolist():
                if item.is_dir(): continue
                if item.filename in seen or not SAFE.fullmatch(item.filename): raise ValueError("unsafe/duplicate zip member")
                seen.add(item.filename)
                total+=item.file_size
                if total>MAX_TOTAL or item.file_size>MAX_FILE: raise ValueError("archive too large")
                emit(item.filename,z.read(item))
    elif a.root.exists():
        for path in sorted(a.root.rglob("*")):
            if path.is_symlink(): raise ValueError("symlink not allowed")
            if not path.is_file(): continue
            size=path.stat().st_size
            total+=size
            if total>MAX_TOTAL or size>MAX_FILE: raise ValueError("evidence too large")
            emit(path.relative_to(a.root).as_posix(),path.read_bytes())
    return 0
if __name__=="__main__": sys.exit(main())
