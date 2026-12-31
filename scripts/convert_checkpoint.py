"""Convert a seven-state Depth-Pool checkpoint to a bare Neu state_dict.

Run from the repository root:
    python -m scripts.convert_checkpoint stage1.safetensors ckpt/neu-classification.pt
    python -m scripts.convert_checkpoint resume.pt ckpt/neu-regression.pt

The source metadata identifies the task and architecture. No training checkout
is required for conversion. Use verify_checkpoint.py for output comparisons.
"""

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import config
from src.model import Neu


@dataclass
class Checkpoint:
    cfg: config
    stage: int
    step: int
    state: dict[str, Tensor]
    source_hashes: dict[str, str]


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _check_architecture(cfg: config, arch: dict) -> None:
    # The fixed-anchor and six-state variants can have exactly the same tensors.
    classification = cfg.task == "classification"
    expected = {
        "model": "neu_pool_no_stats_clf" if classification else "depth_six_anchor_reg",
        "input_anchor": "pool",
        "depth_pool": ["E0", "A1", "H1", "A2", "H2", "A3", "H3"],
        "query_source": "H3",
        "shared_feedback": True,
        "depth_heads": 1,
        "depth_bias": False,
        "depth_gamma": False,
        "attnres": False,
        "final": "readout(H_L)",
        "input_bridge": [cfg.row_dim, cfg.icl_dim],
        "width": cfg.icl_dim,
        "row_layers": cfg.num_encoder_layers,
        "layers": cfg.num_icl_layers,
        "loops": cfg.num_loops,
        "token_heads": cfg.num_icl_heads,
        "ffn": cfg.icl_ffn_dim,
        "head_hidden": cfg.head_hidden_dim,
        ("classes" if classification else "quantiles"): cfg.output_dim,
    }
    if classification:
        expected.update(
            parameters=3_773_318,
            # Literal provenance recorded in the original export, not an import.
            encoder="sdm-0.3.0 RowEmbedding",
            label_projection="onehot_linear",
            output_norm="LayerNorm",
            class_stats_input=False,
            class_stats_logits=False,
        )
    for field, value in expected.items():
        if arch.get(field) != value or type(arch.get(field)) is not type(value):
            raise ValueError(
                f"Incompatible {field}: expected {value!r}, got {arch.get(field)!r}"
            )


def read_checkpoint(path: Path) -> Checkpoint:
    """Read only the weights and identifying metadata from either training format."""
    if path.suffix == ".safetensors":
        from safetensors import safe_open

        with safe_open(path, framework="pt", device="cpu") as source:
            meta = source.metadata() or {}
            names = source.keys()
            state = {name: source.get_tensor(name) for name in names}
        # safetensors.save_model stores shared RoPE tensors once, with named aliases.
        for alias, target in meta.items():
            if alias.endswith(".inv_freq"):
                if (
                    alias in state
                    or not target.endswith(".inv_freq")
                    or target not in state
                ):
                    raise ValueError(f"Invalid shared frequency alias: {alias}")
                state[alias] = state[target]
        task = meta["task"]
        arch = json.loads(meta["architecture"])
        stage, step = int(meta["stage"]), int(meta["steps"])
        plan = path.with_name("plan.json")
        spec = json.loads(plan.read_text(encoding="utf-8")) if plan.is_file() else {}
    else:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if (
            not isinstance(saved, dict)
            or not {"model", "spec", "stage", "step"} <= saved.keys()
        ):
            raise ValueError(
                "Expected a training resume checkpoint with model and spec"
            )
        spec = saved["spec"]
        task = spec["task"]
        arch = spec["architecture"]
        stage, step = int(saved["stage"]), int(saved["step"])
        state = saved["model"]

    cfg = config(task=task)
    _check_architecture(cfg, arch)
    return Checkpoint(cfg, stage, step, state, spec.get("source", {}))


def _rename(key: str, task: str) -> str:
    """Translate the original model namespaces without changing tensor layouts."""
    prefix, _, name = key.partition(".")
    if prefix == "row_embedding":
        if name == "readout_token":
            return "encoder.readout_tokens"
        name = name.replace("y_emb.linear.", "label_embedding.linear.")
        name = name.replace("y_lin.", "label_embedding.linear.")
        name = name.replace("col_blocks.", "column_blocks.")
        name = re.sub(r"^row_blocks\.(\d+)\.", r"row_blocks.\1.block.", name)
        name = name.replace(".key_value_norm.", ".kv_norm.")
        name = name.replace(".mlp.0.", ".ffn_norm.")
        name = name.replace(".mlp.1.", ".ffn.fc1.").replace(".mlp.3.", ".ffn.fc2.")
        name = name.replace(".attn.sdpa.query_scaling.", ".attn.query_scaling.")
        name = name.replace(".query_scaling.gate.", ".query_scaling.gate_mlp.")
        return "encoder." + name.replace(".attn.out_lin.", ".attn.out_proj.")
    if prefix == "icl_block":
        label = (
            "label_embedding."
            if task == "classification"
            else "label_embedding.linear."
        )
        name = name.replace("y_emb.", label).replace("depth.", "evoke.")
        if name.startswith("blocks."):
            name = name.replace(".norm1.", ".attn_norm.").replace(
                ".norm2.", ".ffn_norm."
            )
            name = name.replace(".ffn.0.", ".ffn.fc1.").replace(".ffn.2.", ".ffn.fc2.")
            name = name.replace(".q.", ".attn.q_proj.").replace(
                ".kv.", ".attn.kv_proj."
            )
            name = name.replace(".out.", ".attn.out_proj.")
        return "icl." + name
    raise ValueError(f"Unknown checkpoint key: {key}")


def convert_state_dict(checkpoint: Checkpoint) -> dict[str, Tensor]:
    """Account for every source tensor and require a complete strict Neu load."""
    cfg = checkpoint.cfg
    model = Neu(cfg)
    expected = model.state_dict()
    mapped = {}

    def put(name: str, value: Tensor) -> None:
        if name not in expected or name in mapped:
            raise ValueError(f"Unexpected or duplicate destination: {name}")
        target = expected[name]
        if value.shape != target.shape or value.dtype != target.dtype:
            raise ValueError(f"Incompatible shape or dtype for {name}")
        if not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite weights in {name}")
        mapped[name] = value

    # Neu regenerates the fixed RoPE frequencies as nonpersistent buffers.
    source = checkpoint.state.copy()
    for i, block in enumerate(model.encoder.row_blocks):
        for kind in ("query", "key"):
            name = f"row_embedding.row_blocks.{i}.attn.{kind}_transform.0.inv_freq"
            value = source.pop(name, None)
            freq = block.block.attn.rope.inv_freq
            if (
                value is None
                or value.dtype != freq.dtype
                or not torch.equal(value, freq)
            ):
                raise ValueError(f"Missing or incompatible RoPE frequencies: {name}")

    for name, value in source.items():
        key = _rename(name, cfg.task)
        if ".attn.qkv_lin." in key:
            # The encoder packs all query heads, then all keys, then all values.
            # This split applies to both the projection matrix and its bias.
            dim = cfg.embedding_dim
            query, key_value = value.split((dim, 2 * dim), dim=0)
            put(key.replace(".qkv_lin.", ".q_proj."), query)
            put(key.replace(".qkv_lin.", ".kv_proj."), key_value)
        else:
            put(key, value)

    model.load_state_dict(mapped, strict=True)
    return model.state_dict()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Training .safetensors or resume.pt")
    parser.add_argument("output", type=Path, help="New bare PyTorch state_dict (.pt)")
    parser.add_argument("--sha256", help="Expected SHA-256 of the source file")
    args = parser.parse_args()
    if args.output.suffix not in (".pt", ".pth"):
        parser.error("Use .pt or .pth for the native state_dict")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    torch.set_num_threads(1)
    digest = sha256(args.source)
    if args.sha256 and args.sha256.lower() != digest:
        parser.error("Source SHA-256 mismatch")
    checkpoint = read_checkpoint(args.source)
    state = convert_state_dict(checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        torch.save(state, stream)
    print(f"{checkpoint.cfg.task} stage {checkpoint.stage} step {checkpoint.step}")
    print(f"{len(state)} tensors saved to {args.output}")
    print(f"Source SHA-256 {digest}")
    print(f"Output SHA-256 {sha256(args.output)}")


if __name__ == "__main__":
    main()
