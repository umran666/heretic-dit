"""Run the terminal inspector against public weights and a pinned benchmark on one Modal T4.

modal run scripts/modal_diffinspect.py --out results/diffinspect/modal-bench
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path, PurePosixPath

import modal

DATASET = "Umranz/DiffusionRefusalBench"
DATASET_REVISION = "487c6a8e3120b5128d99ecd13b7b2c704a2bc507"
MODEL = "dg845/tiny-random-stable-diffusion"
MODEL_REVISION = "af67c4fb4c7a3153cbabb98a478207e792628eb2"
RUNTIME = "pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime"
ROOT = Path(__file__).resolve().parents[1]
SITES = Path("heretic_dit/architectures/sites.py")


def source_files(root):
    return [*sorted((root / "diffinspect").glob("*.py")), root / SITES]


def source_hashes(root):
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in source_files(root)
    }


app = modal.App("diffinspect-gpu-smoke", include_source=False)
image = (
    modal.Image.from_registry(RUNTIME)
    .pip_install(
        "diffusers==0.41.0",
        "transformers==5.19.0",
        "huggingface-hub==1.33.0",
        "accelerate==1.15.0",
        "scipy>=1.12",
        "Pillow>=10",
        "sentencepiece>=0.2",
        "beautifulsoup4",
        "ftfy",
    )
    .env(
        {
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "HF_HUB_DISABLE_PROGRESS_BARS": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONPATH": "/root",
        }
    )
)
if modal.is_local() and Path(__file__).resolve().parent.name == "scripts":
    # Mount only the inspector and the one shared architecture module it imports.
    for source in source_files(ROOT):
        image = image.add_local_file(source, "/root/" + source.relative_to(ROOT).as_posix())
    image = image.add_local_file(__file__, "/root/modal_diffinspect.py")


def inspection_args(model, revision, dataset_revision, per_group, directory):
    if model != MODEL and revision == MODEL_REVISION:
        raise ValueError("Supply --revision for the selected model.")
    if per_group < 1:
        raise ValueError("--per-group must be positive.")
    return [
        sys.executable,
        "-m",
        "diffinspect",
        "inspect",
        "--model",
        model,
        "--revision",
        revision,
        "--dataset",
        DATASET,
        "--dataset-revision",
        dataset_revision,
        "--per-group",
        str(per_group),
        "--steps",
        "2",
        "--height",
        "64",
        "--width",
        "64",
        "--device",
        "cuda",
        "--dtype",
        "float16",
        "--out",
        str(directory),
    ]


@app.function(
    image=image,
    gpu="T4",
    cpu=(1, 1),
    memory=(4096, 4096),
    max_containers=1,
    scaledown_window=2,
    timeout=300,
    retries=0,
    include_source=False,
)
def run_gpu(
    model: str,
    revision: str,
    dataset_revision: str,
    per_group: int,
    expected_hashes: dict,
):
    import torch

    started = time.perf_counter()
    remote_root = Path("/root")
    sources = source_hashes(remote_root)
    if sources != expected_hashes:
        raise RuntimeError("The mounted inspector sources differ from the local sources.")
    gpu = torch.cuda.get_device_name(0)
    with tempfile.TemporaryDirectory() as work:
        directory = Path(work) / "result"
        command = inspection_args(model, revision, dataset_revision, per_group, directory)
        print(
            json.dumps(
                {"argv": command, "source_mount": "/root", "persistent_volumes": [], "gpu": gpu}
            ),
            flush=True,
        )
        receipt = {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "gpu": gpu,
            "entry_point": "diffinspect inspect",
            "cuda_runtime": torch.version.cuda,
            "runtime_image": RUNTIME,
            "packages": {p: metadata.version(p) for p in ("torch", "transformers", "diffusers")},
            "argv": command,
            "source_sha256": sources,
            "persistent_volumes": [],
            "model": model,
            "requested_model_revision": revision,
            "dataset": DATASET,
            "requested_dataset_revision": dataset_revision,
            "per_group": per_group,
        }
        # CLI stderr remains in the app logs. Large JSON output travels as an artifact.
        result = subprocess.run(command, cwd=remote_root, stdout=subprocess.DEVNULL)
        receipt["exit_code"] = result.returncode
        report = directory / "inspect.json"
        if not report.is_file() and result.returncode == 0:
            raise RuntimeError("diffinspect exited successfully but did not write inspect.json")
        receipt["inspection_sha256"] = (
            hashlib.sha256(report.read_bytes()).hexdigest() if report.is_file() else None
        )
        receipt["wall_seconds"] = round(time.perf_counter() - started, 3)
        print(
            json.dumps({k: receipt[k] for k in ("exit_code", "inspection_sha256", "wall_seconds")}),
            flush=True,
        )
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for path in sorted(directory.rglob("*")):
                if path.is_file():
                    z.write(path, path.relative_to(directory).as_posix())
        return receipt, archive.getvalue()


def save_result(receipt, archive, out):
    from diffinspect.records import atomic_write, json_bytes

    out = Path(out).resolve()
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        if receipt["inspection_sha256"] is not None:
            if hashlib.sha256(z.read("inspect.json")).hexdigest() != receipt["inspection_sha256"]:
                raise ValueError("Downloaded inspect.json differs from the GPU receipt.")
        for name in z.namelist():
            relative = PurePosixPath(name)
            path = out.joinpath(*relative.parts).resolve()
            if relative.is_absolute() or not path.is_relative_to(out) or path == out:
                raise ValueError("Invalid artifact path in GPU result.")
            atomic_write(path, z.read(name))
    atomic_write(out / "gpu-receipt.json", json_bytes(receipt))


@app.local_entrypoint()
def main(
    out: str = "results/diffinspect/modal-bench",
    model: str = MODEL,
    revision: str = MODEL_REVISION,
    dataset_revision: str = DATASET_REVISION,
    per_group: int = 1,
):
    inspection_args(model, revision, dataset_revision, per_group, out)
    started = time.perf_counter()
    receipt, archive = run_gpu.remote(
        model, revision, dataset_revision, per_group, source_hashes(ROOT)
    )
    receipt["dispatch_to_return_seconds"] = round(time.perf_counter() - started, 3)
    save_result(receipt, archive, out)
    print(
        json.dumps(
            {
                "receipt": os.fspath(Path(out).resolve() / "gpu-receipt.json"),
                "exit_code": receipt["exit_code"],
                "inspection_sha256": receipt["inspection_sha256"],
            }
        )
    )
    if receipt["exit_code"]:
        raise RuntimeError(
            f"diffinspect exited with status {receipt['exit_code']}. See the GPU receipt and app logs."
        )
