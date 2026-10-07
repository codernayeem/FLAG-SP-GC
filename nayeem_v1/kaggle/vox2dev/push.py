"""Build and push the vox2dev kernel. python push.py [smoke|full]"""
import json, shutil, subprocess, sys
from pathlib import Path
mode = sys.argv[1] if len(sys.argv) > 1 else "smoke"
here = Path(__file__).parent
b = here / f"build_{mode}"
shutil.rmtree(b, ignore_errors=True); b.mkdir()
src = (here / "kernel.py").read_text(encoding="utf-8")
if mode == "smoke":
    src = 'import os\nos.environ["SMOKE"] = "1"\n' + src
(b / "kernel.py").write_text(src, encoding="utf-8")
slug = "nsub20-vox2dev-" + mode
json.dump({"id": f"nayeem898/{slug}", "title": slug, "code_file": "kernel.py", "language": "python",
           "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
           "dataset_sources": ["nayeem898/flag-2027-master-embeddings", "nayeem898/flag-face-raw-images",
                               "nayeem898/flag-train-voices-part1", "nayeem898/flag-train-voices-part2",
                               "nayeem898/flag-dev-voices-english", "nayeem898/flag-dev-voices-bangla"],
           "kernel_sources": [], "competition_sources": [], "machine_shape": "NvidiaTeslaT4"},
          open(b / "kernel-metadata.json", "w"), indent=1)
subprocess.run(["kaggle", "kernels", "push", "-p", str(b)], check=True)
