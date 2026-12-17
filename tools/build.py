"""Build the public versions of the run packages from the module tree. No inference or installation."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS = json.loads((ROOT / "tools/snapshots.json").read_text(encoding="utf8"))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def directory(run):
    return ROOT / "modules" / SNAPSHOTS[run]["module"]

def source(run):
    key = SNAPSHOTS[run]["source"]
    if not key:
        raise ValueError(f"{run} has results only. Its original launcher is unavailable.")
    return directory(run) / "src" / key

def pack(run, dest):
    spec = SNAPSHOTS[run]
    src = source(run)
    dest.mkdir(exist_ok=True, parents=True)
    target = dest / (run.lower() + "_7b.zip")
    with zipfile.ZipFile(target, "w") as bundle:
        for name, stamp, method, attrs in spec["members"]:
            if Path(name).name != name:
                raise ValueError(name)
            data = (src / name).read_bytes()
            if name.endswith(".py"):
                ast.parse(data, filename=name, feature_version=(3, 10))
            if name.endswith(".json"):
                json.loads(data)
            info = zipfile.ZipInfo(name, tuple(stamp))
            info.create_system = 3
            info.external_attr = attrs
            bundle.writestr(info, data, compress_type=method)
    if sha(target) != spec["app_sha256"]:
        raise RuntimeError(f"Byte mismatch for {run}. Check source, line endings and zlib version.")
    return target

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", help="Module name, functional entry name, original ID, or all")
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    matches = [k for k,v in SNAPSHOTS.items() if v["source"] and args.run.lower() in
               (k.lower(), v["module"], v["source"], "all")]
    if not matches:
        parser.error("No matching source. See docs/evidence.md for available entries.")
    for run in matches:
        print(pack(run, args.out))
