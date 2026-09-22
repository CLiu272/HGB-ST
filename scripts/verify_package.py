"""Verify files against the release SHA-256 manifest (standard library only)."""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[1]

def main():
    records=json.loads((ROOT/"MANIFEST.json").read_text())
    failures=[]
    for record in records:
        path=ROOT/record["path"]
        if not path.is_file():
            failures.append(record["path"]+": missing")
            continue
        digest=hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda:f.read(1024*1024),b""): digest.update(chunk)
        if path.stat().st_size != record["bytes"] or digest.hexdigest()!=record["sha256"]:
            failures.append(record["path"]+": changed")
    if failures: raise SystemExit("\n".join(failures))
    print(f"Verified {len(records)} files.")

if __name__=="__main__": main()
