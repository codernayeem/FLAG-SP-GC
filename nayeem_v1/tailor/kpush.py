"""Push a tailor head batch to Kaggle. GT never leaves this machine; kernels return dev score files only.

python kpush.py <batch> <configs.py> [--cpu] [--audit]
configs.py defines CONFIGS = [dict(...), ...] and SEEDS.
Code goes to dataset nayeem898/nsub20-tailor-code (flat, versioned); data from nayeem898/nsub20-tailor-pack.
Pull: sh ../kaggle/wait_pull.sh nsub20-tailor-<batch> pulled_<batch>; python evalpull.py pulled_<batch>/out
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
batch, cfg_file = sys.argv[1], Path(sys.argv[2])
gpu = "--cpu" not in sys.argv
audit = "--audit" in sys.argv

stage = here / "stage_code"
if stage.exists():
    shutil.rmtree(stage)
stage.mkdir()
for f in ["th.py", "audit.py"]:
    shutil.copy(here / f, stage / f)
json.dump({"title": "nsub20-tailor-code", "id": "nayeem898/nsub20-tailor-code", "licenses": [{"name": "other"}]},
          open(stage / "dataset-metadata.json", "w"))
r = subprocess.run(["kaggle", "datasets", "version", "-p", str(stage), "-m", batch])
if r.returncode != 0:
    subprocess.run(["kaggle", "datasets", "create", "-p", str(stage)], check=True)

import hashlib, time  # wait until the new code version is live (kernels otherwise mount the old one)
want = hashlib.sha1((here / "th.py").read_bytes()).hexdigest()
for _ in range(60):
    time.sleep(10)
    chk = here / "_chk"
    shutil.rmtree(chk, ignore_errors=True)
    subprocess.run(["kaggle", "datasets", "download", "nayeem898/nsub20-tailor-code", "-f", "th.py", "-p", str(chk)],
                   capture_output=True)
    got = next(chk.glob("th.py*"), None)
    if got and got.suffix == ".zip":
        import zipfile
        zipfile.ZipFile(got).extractall(chk)
        got = chk / "th.py"
    if got and got.exists() and hashlib.sha1(got.read_bytes()).hexdigest() == want:
        print("code version live", flush=True)
        break
shutil.rmtree(here / "_chk", ignore_errors=True)

b = here / f"build_{batch}"
if b.exists():
    shutil.rmtree(b)
b.mkdir()
code = cfg_file.read_text(encoding="utf-8") + f'''

import glob, json, os, sys, time
from pathlib import Path
code_dir = os.path.dirname(glob.glob("/kaggle/input/**/th.py", recursive=True)[0])
_pk = [p for p in glob.glob("/kaggle/input/**/nsub20-tailor-pack", recursive=True) if os.path.isdir(p)]
pack_dir = _pk[0] if _pk else os.path.dirname(glob.glob("/kaggle/input/**/dev__pairs.parquet", recursive=True)[0])
sys.path.insert(0, code_dir)
import torch
import th
dev_t = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device", dev_t, "pack", pack_dir, flush=True)
pack = th.Pack([Path(pack_dir)] + [Path(p) for p in glob.glob("/kaggle/input/**/nsub20-tailor-*", recursive=True) if os.path.isdir(p) and not p.endswith(("-pack", "-code"))])
out = Path("/kaggle/working/out")
out.mkdir(parents=True, exist_ok=True)
if {audit!r}:
    try:
        import audit
        audit.run(pack, out, dev_t)
    except Exception as e:
        import traceback; traceback.print_exc()
        print("[audit fail]", e, flush=True)
    pack.cache.clear()
for kw in CONFIGS:
    try:
        th.run(kw, SEEDS, pack, out, dev_t)
    except Exception as e:
        import traceback; traceback.print_exc()
        print("[fail]", kw.get("tag"), e, flush=True)
    if dev_t.type == "cuda":
        torch.cuda.empty_cache()
'''
(b / "kernel.py").write_text(code, encoding="utf-8")
slug = f"nsub20-tailor-{batch}"
json.dump({"id": f"nayeem898/{slug}", "title": slug, "code_file": "kernel.py", "language": "python",
           "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_internet": False,
           "dataset_sources": ["nayeem898/nsub20-tailor-code", "nayeem898/nsub20-tailor-pack", "nayeem898/nsub20-tailor-win", "nayeem898/nsub20-tailor-extra"],
           "kernel_sources": [], "competition_sources": []}, open(b / "kernel-metadata.json", "w"), indent=1)
subprocess.run(["kaggle", "kernels", "push", "-p", str(b)], check=True)
print("pushed", slug)
