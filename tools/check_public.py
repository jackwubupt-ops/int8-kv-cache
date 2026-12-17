"""Inspect public result bundles without executing experimental or generated code."""
import json
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_KEYS = set("""
environment env host hostname port pid gpu device platform python torch torch_runtime cuda
versions version free_gpu_mib free_mib judge_python judge_platform private_cuda venv
model_path model_files weight_sizes driver time_utc cache_free_gib work_free_gib
""".split())
PRIVATE_TEXT = re.compile(
    r"/(?:root|home|workspace|tmp|usr|opt|dev)/|site-packages|autodl-container|"
    r"127\.0\.0\.1|\b\d{4,6}-\d{10,}\b|-----BEGIN [^\n]*PRIVATE KEY|"
    r"\b(?:ghp_|github_pat_|hf_|sk-)[a-z0-9_-]{18,}", re.I
)

def check_values(node, label):
    if isinstance(node, dict):
        if PRIVATE_KEYS.intersection(key.lower() for key in node):
            raise ValueError(f"Runtime field in {label}")
        for value in node.values():
            check_values(value, label)
    elif isinstance(node, list):
        for value in node:
            if isinstance(value, (list, dict)):
                check_values(value, label)

def check_results():
    archives = sorted(ROOT.glob("modules/*/raw/*.zip"))
    for path in archives:
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                label = f"{path.name}/{name}"
                if Path(name).name != name or name in {"environment.json", "compiler.json"} or name.endswith("_log.txt"):
                    raise ValueError(f"Unexpected file in {label}")
                if re.search(r"\.events\.\d+\.jsonl", name):
                    raise ValueError(f"Process-specific file in {label}")
                payload = z.read(name).decode("utf-8")
                if PRIVATE_TEXT.search(payload):
                    raise ValueError(f"Review local path or private string in {label}")
                if name.endswith(".json"):
                    check_values(json.loads(payload), label)
                elif name.endswith(".jsonl"):
                    for line in payload.splitlines():
                        check_values(json.loads(line), label)
    print(f"Checked {len(archives)} published result bundles for runtime fields and local paths.")

if __name__ == "__main__":
    check_results()
