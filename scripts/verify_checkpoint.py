"""Compare a converted Neu state_dict with its original Depth-Pool model.

From the repository root, supply a trusted training checkout containing
kumo_a and kumo_depth_v1. Verification imports the original model code and
requires its dependencies, including sdm. The converter alone does not.
"""

import argparse
import hashlib
import importlib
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


def load_reference(root: Path, checkpoint: Checkpoint) -> tuple[torch.nn.Module, dict]:
    """Load training parameters under their original names in the original model."""
    pool = Path("kumo_depth_v1/anchor_stage1")
    if not (root / pool / "pool.py").is_file():
        pool = Path("anchor_stage1")
    files = [
        Path("kumo_a/model.py"),
        Path("kumo_a/features.py"),
        Path("kumo_depth_v1/model.py"),
        pool / "pool.py",
    ]
    if checkpoint.cfg.task == "regression":
        files.append(pool / "regression/model.py")
    # The classifier deployment placed anchor_stage1 at the checkout root.
    hashes = {}
    for file in files:
        digest = sha256(root / file)
        name = file.as_posix()
        expected = checkpoint.source_hashes.get(name)
        if expected is None and name.startswith("kumo_depth_v1/anchor_stage1/"):
            expected = checkpoint.source_hashes.get(name.removeprefix("kumo_depth_v1/"))
        if expected is not None and digest != expected:
            raise ValueError(f"Reference file differs from the training run: {file}")
        hashes[name] = digest

    package = ".".join(pool.parts)
    sys.path.insert(0, str(root.resolve()))
    try:
        if checkpoint.cfg.task == "classification":
            module = importlib.import_module(f"{package}.pool")
            model = module.Classifier()
            model.icl_block = module.AnchoredICL("pool")
        else:
            module = importlib.import_module(f"{package}.regression.model")
            model = module.PoolRegressor()
    finally:
        sys.path.pop(0)
    model.load_state_dict(checkpoint.state, strict=True)
    return model.eval(), hashes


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
        for precision in precisions:
            with torch.autocast(
                "cpu", dtype=PRECISIONS[precision], enabled=precision != "fp32"
            ):
                expected = reference(*(value.clone() for value in inputs))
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
    parser.add_argument(
        "--reference-root", type=Path, required=True, help="Trusted training checkout"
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
    reference, hashes = load_reference(args.reference_root, checkpoint)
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
        "reference_sha256": hashes,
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
