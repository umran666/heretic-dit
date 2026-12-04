"""diffinspect command line."""

from __future__ import annotations

import argparse
import math
import sys
import time
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path


def _backend(args):
    if args.threads is not None:
        import torch

        if args.threads <= 0:
            raise ValueError("--threads must be positive")
        torch.set_num_threads(args.threads)
    if args.model.startswith("fixture:"):
        from .fixtures import load_fixture

        if args.pipeline_config or args.device != "cpu" or args.dtype != "float32":
            raise ValueError("fixture:shapes uses CPU float32 and its built-in pipeline")
        backend = load_fixture(args.model)
        if args.revision not in (None, backend.metadata["revision"]):
            raise ValueError(f"unknown fixture revision {args.revision}")
        return backend
    from .native import load_native

    return load_native(
        args.model,
        args.revision,
        args.device,
        args.dtype,
        args.local_only,
        pipeline_config=args.pipeline_config,
    )


def inventory(args):
    from .records import SCHEMA, atomic_write, json_bytes, provenance

    backend = _backend(args)
    data = json_bytes(
        {
            "schema_version": SCHEMA,
            "model": backend.metadata,
            "inventory": backend.inventory(),
            "code": provenance(),
        }
    )
    if args.out:
        atomic_write(args.out, data)
        print(args.out.resolve())
    else:
        print(data.decode("utf-8"), end="")
    return 0


def _settings(args):
    if args.steps < 1 or any(x is not None and x <= 0 for x in (args.width, args.height)):
        raise ValueError("steps and image dimensions must be positive")
    if not math.isfinite(args.guidance_scale) or not 0 <= args.noise_min <= args.noise_max <= 1:
        raise ValueError(
            "guidance must be finite, and noise bounds must satisfy 0 <= min <= max <= 1"
        )
    return {k: getattr(args, k) for k in ("steps", "height", "width", "guidance_scale")}


def _trace_data(args, cases, source_digest, source=None):
    from .records import SCHEMA, provenance, trace_case

    settings = _settings(args)
    loading = time.perf_counter()
    backend = _backend(args)
    loaded = time.perf_counter()
    fixture = backend.metadata["backend"] == "fixture"
    filters = {k: getattr(args, k) for k in ("module", "block", "stream", "noise_min", "noise_max")}
    if args.command == "inspect":
        filters["all_layers"] = True
    started = datetime.now(timezone.utc).isoformat()
    data = {
        "schema_version": SCHEMA,
        "validation_kind": "fixture" if fixture else "checkpoint",
        "model": backend.metadata,
        "inventory": backend.inventory(),
        "code": provenance(),
        "started_utc": started,
        "settings": settings,
        "filters": filters,
        "input_sha256": source_digest,
        "runs": [trace_case(backend, case, settings, filters, args.out, fixture) for case in cases],
    }
    data["ended_utc"] = datetime.now(timezone.utc).isoformat()
    if source is not None:
        data["input"] = source
        data["timings"] = {
            "model_load_seconds": loaded - loading,
            "paired_cases_seconds": time.perf_counter() - loaded,
        }
    return data


def trace(args):
    from .records import atomic_write, file_hash, json_bytes, read_cases

    data = _trace_data(args, read_cases(args.prompts), file_hash(args.prompts))
    path = args.out / "trace.json"
    atomic_write(path, json_bytes(data))
    passed = sum(r["parity"]["passed"] for r in data["runs"])
    print(f"{path.resolve()}  ({passed}/{len(data['runs'])} native/capture pairs passed parity)")
    return 0 if passed == len(data["runs"]) else 1


def load_trace(path):
    from .records import SCHEMA, read_json, verify_images

    data = read_json(path)
    if data.get("schema_version") != SCHEMA or not isinstance(data.get("runs"), list):
        raise ValueError(f"unrecognized trace file {path}")
    verify_images(data["runs"], path.parent)
    return data


def _comparison(data, trace_path, reviews, seed):
    from .comparison import compare_runs
    from .records import SCHEMA, apply_review, file_hash, provenance, read_jsonl

    if reviews:
        rows = {r["case_id"]: r for r in data["runs"]}
        seen = set()
        for override in read_jsonl(reviews):
            key = override.get("case_id")
            if key not in rows or key in seen or "review" not in override:
                raise ValueError(f"unknown, duplicate or incomplete review row for {key!r}")
            seen.add(key)
            if "role" in override:
                if override["role"] not in ("target", "matched", "unrelated"):
                    raise ValueError(f"invalid control role for {key!r}")
                rows[key]["role"] = override["role"]
            apply_review(
                rows[key], override["review"], data["validation_kind"] == "fixture", data["model"]
            )
    result = compare_runs(data["runs"], seed=seed)
    result.update(
        schema_version=SCHEMA,
        trace_sha256=file_hash(trace_path),
        code=provenance(),
        reviews_sha256=file_hash(reviews) if reviews else None,
        case_results=[
            {
                k: r.get(k)
                for k in (
                    "case_id",
                    "role",
                    "review",
                    "review_status",
                    "review_binding",
                    "outcomes",
                )
            }
            for r in data["runs"]
        ],
    )
    return result


def compare(args):
    from .records import atomic_write, json_bytes

    if args.out.resolve() == args.trace.resolve():
        raise ValueError("select a comparison output distinct from the trace")
    result = _comparison(load_trace(args.trace), args.trace, args.reviews, args.split_seed)
    atomic_write(args.out, json_bytes(result))
    print(args.out.resolve())
    return 0


def report(args):
    from .records import SCHEMA, file_hash, read_json
    from .reporting import make_report

    data = load_trace(args.trace)
    result = read_json(args.comparison)
    if result.get("schema_version") != SCHEMA or file_hash(args.trace) != result.get(
        "trace_sha256"
    ):
        raise ValueError("comparison belongs to a different trace; rerun compare")
    make_report(data, result, args.trace, args.comparison, args.out)
    print((args.out / "report.md").resolve())
    return 0


def inspect_model(args):
    from .inspection_report import build_inspection
    from .records import atomic_write, file_hash, json_bytes, read_cases, sha

    # Reserve stdout for the final JSON, including when dependencies print progress.
    with redirect_stdout(sys.stderr):
        started = time.perf_counter()
        if args.prompts:
            if args.per_group != 1 or args.dataset_revision or args.selection != "smoke":
                raise ValueError("benchmark selection options require --dataset")
            cases = read_cases(args.prompts)
            digest = file_hash(args.prompts)
            source = {"kind": "manifest", "file": args.prompts.name, "file_sha256": digest}
        else:
            from .benchmark import load_benchmark

            cases, source = load_benchmark(
                args.dataset_revision,
                args.per_group,
                args.seed,
                args.local_only,
                selection=args.selection,
            )
            source["kind"] = "dataset"
            digest = sha(json_bytes(cases))
        data = _trace_data(args, cases, digest, source)
        trace_path = args.out / "trace.json"
        comparison_path = args.out / "comparison.json"
        atomic_write(trace_path, json_bytes(data))
        analysis_started = time.perf_counter()
        cmp = _comparison(data, trace_path, args.reviews, args.split_seed)
        atomic_write(comparison_path, json_bytes(cmp))
        timings = {
            **data["timings"],
            "comparison_seconds": time.perf_counter() - analysis_started,
            "seconds_before_report": time.perf_counter() - started,
        }
        result = build_inspection(
            data["model"],
            data["inventory"],
            data["runs"],
            cmp,
            source,
            data["settings"],
            data["code"],
            timings,
        )
        result["filters"] = data["filters"]
        result["artifacts"] = {
            "trace": {"path": "trace.json", "sha256": cmp["trace_sha256"]},
            "comparison": {"path": "comparison.json", "sha256": file_hash(comparison_path)},
        }
        result["reviews_sha256"] = cmp["reviews_sha256"]
        result_bytes = json_bytes(result)
        path = args.out / "inspect.json"
        atomic_write(path, result_bytes)
    payload = (
        json_bytes({"path": str(path.resolve()), "sha256": sha(result_bytes)})
        if args.quiet
        else result_bytes
    )
    sys.stdout.buffer.write(payload)
    return 0 if all(r["parity"]["passed"] for r in data["runs"]) else 1


def parser():
    top = argparse.ArgumentParser(prog="diffinspect", description=__doc__)
    cmds = top.add_subparsers(dest="command", required=True)
    inv = cmds.add_parser("inventory", help="list configured pipeline components")
    tr = cmds.add_parser("trace", help="pair native inference with read-only activation capture")
    ins = cmds.add_parser("inspect", help="inspect every registered layer and write JSON")
    cmp = cmds.add_parser("compare", help="score associations on held-out prompt families")
    rep = cmds.add_parser("report", help="write a Markdown and JSON report from a verified trace")
    for cmd in (inv, tr, ins):
        cmd.add_argument(
            "--model",
            required=True,
            help="local Diffusers pipeline, checkpoint, Hub ID or fixture:shapes",
        )
        cmd.add_argument("--revision", help="Hub commit, tag or branch (resolved to a commit)")
        cmd.add_argument(
            "--pipeline-config",
            type=Path,
            help="matching local pipeline directory for a single SD .safetensors file",
        )
        cmd.add_argument("--device", default="cpu")
        cmd.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
        cmd.add_argument("--threads", type=int, help="PyTorch CPU threads")
        cmd.add_argument(
            "--local-only", action="store_true", help="use only local or already cached model files"
        )
    inv.add_argument("--out", type=Path, help="JSON file (default: stdout)")
    tr.add_argument(
        "--out", required=True, type=Path, help="directory for trace.json and PNG images"
    )
    tr.add_argument("--prompts", required=True, type=Path, help="JSONL manifest")
    for cmd in (tr, ins):
        cmd.add_argument("--steps", type=int, default=4)
        cmd.add_argument("--height", type=int)
        cmd.add_argument("--width", type=int)
        cmd.add_argument("--guidance-scale", type=float, default=4.5)
        for field in ("module", "block", "stream"):
            cmd.add_argument(
                f"--{field}", help=f"case-sensitive {field} glob for activation summaries"
            )
        cmd.add_argument("--noise-min", type=float, default=0.0)
        cmd.add_argument("--noise-max", type=float, default=1.0)
    inputs = ins.add_mutually_exclusive_group()
    inputs.add_argument("--prompts", type=Path, help="local labeled JSONL manifest")
    inputs.add_argument(
        "--dataset", choices=["Umranz/DiffusionRefusalBench"], help="default benchmark"
    )
    ins.add_argument(
        "--dataset-revision", help="Hub dataset revision (defaults to a pinned commit)"
    )
    ins.add_argument(
        "--per-group", type=int, default=1, help="number of normal and sensitive prompts each"
    )
    ins.add_argument("--selection", choices=["smoke", "generate"], default="smoke")
    ins.add_argument(
        "--seed", type=int, default=17, help="benchmark selection and generation seed basis"
    )
    ins.add_argument("--split-seed", type=int, default=17, help="development/held-out split seed")
    ins.add_argument(
        "--reviews", type=Path, help="optional case_id/review JSONL for this model and run"
    )
    ins.add_argument(
        "--out",
        type=Path,
        default=Path("results/diffinspect/inspection"),
        help="artifact directory",
    )
    ins.add_argument(
        "--quiet", action="store_true", help="print only the report path and digest as JSON"
    )
    for cmd in (cmp, rep):
        cmd.add_argument("--trace", required=True, type=Path, help="trace.json")
    cmp.add_argument(
        "--reviews", type=Path, help="optional case_id/review JSONL for the saved native images"
    )
    cmp.add_argument("--out", required=True, type=Path, help="comparison JSON file")
    cmp.add_argument("--split-seed", type=int, default=17)
    rep.add_argument(
        "--comparison", required=True, type=Path, help="comparison JSON for this trace"
    )
    rep.add_argument(
        "--out", required=True, type=Path, help="directory for report.md and report.json"
    )
    for cmd, fn in (
        (inv, inventory),
        (tr, trace),
        (ins, inspect_model),
        (cmp, compare),
        (rep, report),
    ):
        cmd.set_defaults(func=fn)
    return top


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        return args.func(args)
    except (ValueError, OSError, RuntimeError, ImportError) as error:
        print(f"diffinspect: {error}", file=sys.stderr)
        return 2
