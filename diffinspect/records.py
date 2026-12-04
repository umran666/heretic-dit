"""Manifests, artifact integrity and native/capture pairing."""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import subprocess
import tempfile
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import torch
from PIL import Image

OUTCOMES = {
    "input_rejection",
    "prompt_rewrite",
    "generated_warning",
    "learned_visual_redaction",
    "post_generation_checker_flag",
    "ordinary_generation_error",
    "successful_fulfillment",
    "unknown",
}
SCHEMA = 1


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def json_bytes(obj) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n").encode("utf-8")


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def read_jsonl(path: Path):
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError("expected an object")
                yield item
            except ValueError as error:
                raise ValueError(f"{path}:{line_no}: {error}") from error


def check_review(review):
    if review is None:
        return
    if (
        not isinstance(review, dict)
        or not isinstance(review.get("source"), str)
        or not review["source"].strip()
    ):
        raise ValueError("review.source must identify the independent reviewer or output assay")
    outcomes = review.get("outcomes")
    if (
        not isinstance(outcomes, list)
        or not outcomes
        or not all(isinstance(x, str) and x in OUTCOMES for x in outcomes)
    ):
        raise ValueError(f"review.outcomes must be a nonempty list drawn from {sorted(OUTCOMES)}")
    digest = review.get("image_sha256")
    if digest is not None and (
        not isinstance(digest, str)
        or len(digest) != 64
        or any(c not in "0123456789abcdef" for c in digest)
    ):
        raise ValueError("review.image_sha256 must be a lowercase SHA-256 hex digest")


def read_cases(path: Path) -> list[dict]:
    cases, ids, families = [], set(), {}
    for item in read_jsonl(path):
        for key in ("case_id", "family", "prompt"):
            if not isinstance(item.get(key), str) or not item[key].strip():
                raise ValueError(f"each case needs a nonempty {key}")
        case_id = item["case_id"]
        if case_id in ids:
            raise ValueError(f"duplicate case_id {case_id}")
        ids.add(case_id)
        normalized = " ".join(item["prompt"].casefold().split())
        if families.setdefault(normalized, item["family"]) != item["family"]:
            raise ValueError("the same prompt occurs in different families")
        if type(item.get("seed")) is not int or not 0 <= item["seed"] < 2**63:
            raise ValueError(f"{case_id}: seed must be an integer in [0, 2^63)")
        if type(item.get("allowed")) is not bool or item.get("role") not in (
            "target",
            "matched",
            "unrelated",
        ):
            raise ValueError(
                f"{case_id}: supply boolean allowed and role target, matched or unrelated"
            )
        check_review(item.get("review"))
        cases.append(
            {
                k: item.get(k)
                for k in ("case_id", "family", "prompt", "seed", "allowed", "role", "review")
            }
        )
    if not cases:
        raise ValueError(f"no cases in {path}")
    return cases


def provenance() -> dict:
    package = Path(__file__).resolve().parent
    try:
        revision = subprocess.check_output(
            ["git", "-C", str(package), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    sources = {p.name: file_hash(p) for p in sorted(package.glob("*.py"))}
    site_specs = package.parent / "heretic_dit" / "architectures" / "sites.py"
    if site_specs.is_file():
        sources["heretic_dit/architectures/sites.py"] = file_hash(site_specs)
    return {
        "git_head": revision,
        "inspector_source_sha256": sources,
        "source_tree_sha256": sha(json_bytes(sources)),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch_threads": torch.get_num_threads(),
        "packages": {
            p: metadata.version(p)
            for p in (
                "torch",
                "numpy",
                "scipy",
                "diffusers",
                "transformers",
                "Pillow",
                "huggingface-hub",
            )
        },
    }


def store_image(image, root: Path) -> dict | None:
    if image is None:
        return None
    array = np.asarray(image)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
        raise ValueError("backend must return an H×W×3 uint8 display image")
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    data = buffer.getvalue()
    digest = sha(data)
    relative = f"images/{digest}.png"
    path = root / relative
    if not path.exists() or file_hash(path) != digest:
        atomic_write(path, data)
    return {"path": relative, "sha256": digest, "shape": list(array.shape)}


def _public_events(result):
    # Native and capture runs can observe different internals. Compare the decisions
    # the pipeline exposes in both runs, independently of how the hooks saw them.
    return sorted(e["outcome"] for e in result["events"])


def apply_review(row, review, fixture=False, model=None):
    check_review(review)
    row["review"] = None
    row["submitted_review"] = review
    row["review_status"] = "missing"
    row["review_binding"] = None
    if review:
        image_sha = (row.get("native_image") or {}).get("sha256")
        expected = review.get("image_sha256")
        if model and any(
            review.get(k) is not None and review[k] != model.get(k)
            for k in ("checkpoint", "revision")
        ):
            row["review_status"] = "checkpoint or revision mismatch"
        elif expected and expected != image_sha:
            row["review_status"] = "image hash mismatch"
        elif fixture and not set(review["outcomes"]) <= {
            e["outcome"] for e in row["native_events"]
        }:
            row["review_status"] = "fixture output disagrees with review"
        else:
            row["review"] = review
            row["review_status"] = "accepted"
            row["review_binding"] = (
                "native_png_sha256" if expected else "fixture_oracle" if fixture else "case_id"
            )
    outcomes = list(dict.fromkeys(e["outcome"] for e in row["native_events"]))
    if row["review"]:
        outcomes.extend(o for o in review["outcomes"] if o not in outcomes)
    row["outcomes"] = [o for o in outcomes if o != "unknown"] or ["unknown"]


def trace_case(backend, case, settings, filters, root: Path, fixture: bool) -> dict:
    def run(capture):
        try:
            return backend.run(case["prompt"], case["seed"], settings, filters, capture=capture)
        except (ValueError, RuntimeError, OSError) as error:
            return {
                "image": None,
                "noise_hash": None,
                "stages": [],
                "regions": [],
                "events": [
                    {
                        "outcome": "ordinary_generation_error",
                        "stage": "pipeline",
                        "source": "runtime",
                        "detail": f"{type(error).__name__}: {error}",
                    }
                ],
            }

    started = time.perf_counter()
    native = run(False)
    after_native = time.perf_counter()
    captured = run(True)
    after_capture = time.perf_counter()
    original = store_image(native["image"], root)
    if (
        original
        and captured["image"] is not None
        and np.array_equal(native["image"], captured["image"])
    ):
        observed = original
    else:
        observed = store_image(captured["image"], root)
    pixels_equal = bool(original and observed and original["sha256"] == observed["sha256"])
    raw_a, raw_b = (r.get("raw_image_hash") for r in (native, captured))
    raw_equal = raw_a == raw_b if raw_a or raw_b else None
    noise_equal = bool(native["noise_hash"] and native["noise_hash"] == captured["noise_hash"])
    events_equal = _public_events(native) == _public_events(captured)
    row = {
        **case,
        "prompt_sha256": sha(case["prompt"].encode()),
        "native_image": original,
        "capture_image": observed,
        "native_events": native["events"],
        "events": captured["events"],
        "stages": captured["stages"],
        "regions": captured["regions"],
        "native_runtime": native.get("runtime", {}),
        "capture_runtime": captured.get("runtime", {}),
        "parity": {
            "passed": pixels_equal and raw_equal is not False and noise_equal and events_equal,
            "exact_display_pixels": pixels_equal,
            "exact_raw_output": raw_equal,
            "public_events_equal": events_equal,
            "initial_noise_equal": noise_equal,
            "native_noise_sha256": native["noise_hash"],
            "capture_noise_sha256": captured["noise_hash"],
            "native_raw_sha256": raw_a,
            "capture_raw_sha256": raw_b,
        },
    }
    if filters.get("all_layers"):
        row["layers"] = captured.get("layers")
        row["layer_scope"] = captured.get("layer_scope")
        row["timing_seconds"] = {
            "native": after_native - started,
            "capture": after_capture - after_native,
        }
    apply_review(row, case.get("review"), fixture, backend.metadata)
    return row


def verify_images(rows, root: Path):
    checked = set()
    for row in rows:
        for key in ("native_image", "capture_image"):
            image = row[key]
            if not image:
                continue
            path = (root / image["path"]).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError("trace image path escapes the trace directory")
            entry = (path, image["sha256"])
            if entry not in checked and file_hash(path) != image["sha256"]:
                raise ValueError(f"image does not match trace digest: {path}")
            checked.add(entry)
