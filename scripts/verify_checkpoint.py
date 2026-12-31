"""Verify a native Neu state_dict against the source and saved reference outputs.

Use --reference-root for a directory of <task>-<step>.pt fixtures or
--reference for a specific fixture. Each contains the original training
model's outputs for verification_tables(), the input digests, seed, source
checkpoint SHA-256, task and step. No training code is loaded.
"""

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.convert_checkpoint import (
    Checkpoint,
    convert_state_dict,
    read_checkpoint,
    sha256,
)
from src.model import Neu

PRECISIONS = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def load_reference(path: Path, source: Path, checkpoint: Checkpoint, seed: int) -> dict:
    """Only accept outputs recorded for these exact weights and verification inputs."""
    reference = torch.load(path, map_location="cpu", weights_only=True)
    expected = {
        "source_sha256": sha256(source),
        "step": checkpoint.step,
        "task": checkpoint.cfg.task,
        "seed": seed,
    }
    for key, value in expected.items():
        if reference.get(key) != value:
            raise ValueError(f"Reference {key} does not match")
    return reference["cases"]


def load_native(path: Path, checkpoint: Checkpoint) -> Neu:
    """Reload the exported file and compare every tensor before checking outputs."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = Neu(checkpoint.cfg)
    model.load_state_dict(state, strict=True)
    expected = convert_state_dict(checkpoint)
    for name, tensor in state.items():
        if tensor.dtype != expected[name].dtype or not torch.equal(
            tensor, expected[name]
        ):
            raise ValueError(f"Converted weights differ from the source: {name}")
    return model.eval()


def verification_tables(task: str, seed: int):
    """Generate identical inputs for both models, including missing and padded cells."""
    rng = torch.Generator().manual_seed(seed)
    for kind, rows, context, widths in (
        ("numeric", 23, 14, [7]),
        ("categorical", 17, 9, [1, 6]),
        ("mixed", 43, 31, [4, 13]),
        ("wide", 64, 39, [21, 40]),
    ):
        batch, columns = len(widths), max(widths)
        x = torch.randn(batch, rows, columns, generator=rng)
        mask = torch.rand(batch, columns, generator=rng) < 0.5
        if kind in ("numeric", "categorical"):
            mask.fill_(kind == "categorical")
        x = torch.where(mask[:, None], (2 * x).round(), x)
        x[:, context, :] = x[:, 0, :]
        x[:, 1, 0] = torch.nan
        x[:, -1, 0] = torch.nan
        x[0, :context, 1] = torch.nan
        if task == "classification":
            y = torch.randint(0, 5, (batch, context), generator=rng)
        else:
            y = torch.randn(batch, context, generator=rng)
            y = (y - y.mean(dim=1, keepdim=True)) / y.std(dim=1, keepdim=True)
        yield kind, (x, y, mask, torch.tensor(widths, dtype=torch.int32))


@torch.inference_mode()
def compare(reference, native, precisions, seed):
    results = []
    for kind, inputs in verification_tables(native.config.task, seed):
        x, y, _, widths = inputs
        digest = hashlib.sha256()
        for value in inputs:
            digest.update(value.numpy().tobytes())
        shape = (x.size(0), x.size(1) - y.size(1), native.config.output_dim)
        case = reference[kind]
        if case["input_sha256"] != digest.hexdigest():
            raise ValueError(f"Changed verification inputs for {kind}")
        for precision in precisions:
            expected = case[precision]
            with torch.autocast(
                "cpu", dtype=PRECISIONS[precision], enabled=precision != "fp32"
            ):
                actual = native(*inputs)
            if actual.shape != shape or expected.shape != shape:
                raise ValueError(f"Unexpected output shape for {kind} / {precision}")
            if not (actual.isfinite().all() and expected.isfinite().all()):
                raise ValueError(f"Nonfinite predictions for {kind} / {precision}")
            error = (actual - expected).abs()
            results.append(
                {
                    "case": kind,
                    "precision": precision,
                    "input_sha256": digest.hexdigest(),
                    "context_rows": y.size(1),
                    "widths": widths.tolist(),
                    "output_shape": list(shape),
                    "output_dtype": str(actual.dtype),
                    "max_abs_error": error.max().item(),
                    "mean_abs_error": error.mean().item(),
                    "exact": actual.dtype == expected.dtype
                    and torch.equal(actual, expected),
                }
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("native", type=Path)
    outputs = parser.add_mutually_exclusive_group(required=True)
    outputs.add_argument("--reference", type=Path, help="Saved reference outputs (.pt)")
    outputs.add_argument(
        "--reference-root", type=Path, help="Directory of saved reference outputs"
    )
    parser.add_argument("--precision", choices=PRECISIONS, nargs="+", default=["fp32"])
    parser.add_argument("--seed", type=int, default=412)
    parser.add_argument("--report", type=Path, help="New JSON file for per-case errors")
    args = parser.parse_args()
    if args.report and args.report.exists():
        parser.error(f"Report already exists: {args.report}")
    torch.set_num_threads(1)
    checkpoint = read_checkpoint(args.source)
    native = load_native(args.native, checkpoint)
    path = (
        args.reference
        or args.reference_root / f"{checkpoint.cfg.task}-{checkpoint.step}.pt"
    )
    reference = load_reference(path, args.source, checkpoint, args.seed)
    checks = compare(reference, native, args.precision, args.seed)
    report = {
        "task": checkpoint.cfg.task,
        "stage": checkpoint.stage,
        "step": checkpoint.step,
        "prediction": "logits"
        if checkpoint.cfg.task == "classification"
        else "quantiles",
        "config": asdict(checkpoint.cfg),
        "device": "cpu",
        "torch_version": torch.__version__,
        "reference_sha256": sha256(path),
        "seed": args.seed,
        "source": args.source.name,
        "source_sha256": sha256(args.source),
        "native": args.native.name,
        "native_sha256": sha256(args.native),
        "state_dict_keys": len(native.state_dict()),
        "parameters": sum(p.numel() for p in native.parameters()),
        "max_abs_error": max(case["max_abs_error"] for case in checks),
        "exact": all(case["exact"] for case in checks),
        "checks": checks,
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(f"{report['task']} step {checkpoint.step}, {len(checks)} comparisons")
    for case in checks:
        print(
            case["case"], case["precision"], case["output_shape"], case["max_abs_error"]
        )
    if not report["exact"]:
        raise SystemExit("Outputs differ. See per-case maximum absolute errors above.")
    print("All output elements and all converted parameters match exactly.")


if __name__ == "__main__":
    main()
