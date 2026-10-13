"""Run head configs on a Kaggle CPU session. GT never leaves this machine.

python kaggle/heads/push.py <batch_name> <configs.py>   (configs.py defines CONFIGS = [dict(...), ...], SEEDS = 3)
Stages code + feats into dataset nayeem898/nsub20-code (versioned), pushes kernel nsub20-heads-<batch>.
Pull: kaggle/wait_pull.sh nsub20-heads-<batch> kaggle/heads/pulled_<batch>; python run.py --eval kaggle/heads/pulled_<batch>/out
"""
import json, shutil, subprocess, sys
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[1]
batch, cfg_file = sys.argv[1], Path(sys.argv[2])
stage = here / "stage_code"
if stage.exists():
    shutil.rmtree(stage)
(stage / "feats").mkdir(parents=True)
for f in ["lib.py", "heads.py", "run.py", "cues.py", "gender.py", "cca.py"]:
    shutil.copy(root / f, stage / f)
shutil.copy(root.parent / "dataset" / "meta_file_train_set.csv", stage / "train_gender.csv")
for f in (root / "feats").glob("*"):
    if f.name.startswith(("flag_", "vox2dev_")):
        shutil.copy(f, stage / "feats" / f.name)

# Copy newly created local external datasets (e.g. ext4_mavceleb_v2) so they are immediately available
ext4_src = root.parent / "nym_data" / "master_embeddings_kaggle" / "external" / "ext4_mavceleb_v2"
if ext4_src.exists():
    shutil.copytree(ext4_src, stage / "external" / "ext4_mavceleb_v2", dirs_exist_ok=True)

json.dump({"title": "nsub20-code", "id": "nayeem898/nsub20-code", "licenses": [{"name": "other"}]},
          open(stage / "dataset-metadata.json", "w"))
r = subprocess.run(["kaggle", "datasets", "version", "-p", str(stage), "-m", batch, "--dir-mode", "zip"])
if r.returncode != 0:
    subprocess.run(["kaggle", "datasets", "create", "-p", str(stage), "--dir-mode", "zip"], check=True)

b = here / f"build_{batch}"
if b.exists():
    shutil.rmtree(b)
b.mkdir()
code = cfg_file.read_text(encoding="utf-8") + '''

import glob, json, os, shutil, sys, time
src = os.path.dirname(glob.glob("/kaggle/input/**/heads.py", recursive=True)[0])
shutil.copytree(src, "/kaggle/working/code", dirs_exist_ok=True)
for z in glob.glob("/kaggle/working/code/*.zip") + glob.glob("/kaggle/working/code/*/*.zip"):
    dst_dir = "/kaggle/working/code/external" if "external" in z else "/kaggle/working/code/feats"
    os.makedirs(dst_dir, exist_ok=True)
    shutil.unpack_archive(z, dst_dir)
sys.path.insert(0, "/kaggle/working/code")
os.chdir("/kaggle/working/code")
import run
run.OUT = run.Path("/kaggle/working/out"); run.SC = run.OUT
cfgs = {}
for kw in CONFIGS:
    t = time.time()
    run.run(kw, SEEDS)
    cfgs[run.tag_of(kw)] = kw
    json.dump(cfgs, open("/kaggle/working/out/configs.json", "w"))
shutil.rmtree("/kaggle/working/code")
'''
(b / "kernel.py").write_text(code, encoding="utf-8")
slug = f"nsub20-heads-{batch}"
json.dump({"id": f"nayeem898/{slug}", "title": slug, "code_file": "kernel.py", "language": "python",
           "kernel_type": "script", "is_private": True, "enable_gpu": False, "enable_internet": True,
           "dataset_sources": ["nayeem898/nsub20-code", "nayeem898/flag-2027-master-embeddings"],
           "kernel_sources": [], "competition_sources": []}, open(b / "kernel-metadata.json", "w"), indent=1)
subprocess.run(["kaggle", "kernels", "push", "-p", str(b)], check=True)
print("pushed", slug)
