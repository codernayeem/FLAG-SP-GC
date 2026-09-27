"""Push a job to Kaggle as a private script kernel.

    python -m flag.kaggle.push smoke --module flag.jobs.smoke --gpu t4
    python -m flag.kaggle.push extract-faces --module flag.jobs.extract_faces --gpu t4 -- --encoders arcface_r50

The kernel attaches the private code dataset (run `python -m flag.kaggle.sync_code` first) and,
unless --no-data, the private data dataset. Job modules live in flag.jobs and write to $FLAG_OUT.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from flag.kaggle.common import (
    ACCELERATORS,
    CODE_DATASET,
    DATA_DATASET,
    REPO_ROOT,
    STAGING,
    fresh_dir,
    kaggle,
    now_utc,
    slug,
    username,
)

TEMPLATE = Path(__file__).with_name("launcher_template.py")
JOBS_LOG = REPO_ROOT / "docs" / "kaggle_jobs.csv"


def render_launcher(module: str, job_args: list[str], data: bool, resume: str = "") -> str:
    text = TEMPLATE.read_text()
    return (
        text.replace("__JOB_MODULE__", module)
        .replace("__JOB_ARGS__", json.dumps(job_args))
        .replace("__CODE_DATASET__", CODE_DATASET)
        .replace("__DATA_DATASET__", DATA_DATASET if data else "")
        .replace("__RESUME_KERNEL__", resume.split("/")[-1])
    )


def kernel_metadata(
    name: str, gpu: str, internet: bool, datasets: list[str], kernels: list[str] | None = None
) -> dict:
    user = username()
    return {
        "id": f"{user}/{slug('flag27-' + name)}",
        "title": slug("flag27-" + name),
        "code_file": "launcher.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true" if gpu != "cpu" else "false",
        "enable_tpu": "false",
        "enable_internet": "true" if internet else "false",
        "machine_shape": ACCELERATORS[gpu],
        "dataset_sources": [d if "/" in d else f"{user}/{d}" for d in datasets],
        "competition_sources": [],
        "kernel_sources": [k if "/" in k else f"{user}/{k}" for k in (kernels or [])],
        "model_sources": [],
    }


def push(
    name,
    module,
    job_args,
    gpu="t4",
    internet=True,
    data=True,
    extra=(),
    dry_run=False,
    resume_from: str = "",
) -> str:
    """resume_from: a previous kernel whose output is attached and exposed as $FLAG_RESUME.
    Use a NEW kernel name when resuming, so the source kernel's output is not overwritten."""
    datasets = [CODE_DATASET] + ([DATA_DATASET] if data else []) + list(extra)
    kernels = []
    if resume_from.startswith("dataset:"):  # errored kernels' outputs do not attach; use a dataset
        resume_from = resume_from.removeprefix("dataset:")
        datasets.append(resume_from)
    elif resume_from:
        kernels = [resume_from]
    meta = kernel_metadata(name, gpu, internet, datasets, kernels)
    if resume_from and resume_from.split("/")[-1] == meta["title"]:
        raise ValueError(
            "resume into a new kernel name; resuming into itself overwrites its output"
        )
    folder = fresh_dir(STAGING / "kernels" / meta["title"])
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    (folder / "launcher.py").write_text(render_launcher(module, list(job_args), data, resume_from))
    if not dry_run:
        out = kaggle("kernels", "push", "-p", str(folder))
        print(out)
        if "error" in out.lower():  # the CLI exits 0 on e.g. "Maximum batch GPU session count"
            raise RuntimeError(f"kaggle kernels push failed for {meta['id']}: {out.strip()}")
        new =not JOBS_LOG.exists()
        with open(JOBS_LOG, "a", newline="") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["pushed_utc", "kernel", "module", "args", "gpu"])
            w.writerow([now_utc(), meta["id"], module, " ".join(job_args), gpu])
    return meta["id"]


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    job_args: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, job_args = argv[:cut], argv[cut + 1 :]
    ap = argparse.ArgumentParser(prog="flag.kaggle.push")
    ap.add_argument("name")
    ap.add_argument("--module", required=True)
    ap.add_argument("--gpu", choices=list(ACCELERATORS), default="t4")
    ap.add_argument("--no-internet", action="store_true")
    ap.add_argument("--no-data", action="store_true")
    ap.add_argument("--datasets", default="", help="extra datasets, comma separated")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--resume-from", default="", help="previous kernel whose output to resume")
    a = ap.parse_args(argv)
    extra = [d for d in a.datasets.split(",") if d]
    ref = push(
        a.name,
        a.module,
        job_args,
        a.gpu,
        not a.no_internet,
        not a.no_data,
        extra,
        a.dry_run,
        a.resume_from,
    )
    print(f"kernel: {ref}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
