"""Merge the Lento-Dex LoRA adapter into Lento 1.0 and save a model that can be served.

Usage:
  python scripts/merge_adapter.py --base RLinf/Lento-1.0 --out Lento-Dex-v2
  python scripts/merge_adapter.py --base /path/to/Lento-1.0 --adapter checkpoints/lento-dex-v2-adapter --out Lento-Dex-v2

--base is a local folder or a Hugging Face model id (downloaded if needed, about 52 GB).
The output is another 52 GB. No GPU is needed: the script handles one weight file at a time,
so memory use stays around the size of the largest file. Needs torch, safetensors and, for
downloads, huggingface_hub:  pip install -e ".[merge]"

Weights the adapter does not touch, the config and the tokenizer are copied unchanged.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

PREFIX = "base_model.model."  # added by PEFT in front of the base model's own names
REPO = Path(__file__).resolve().parents[1]


def load_adapter(folder: Path) -> tuple[dict[str, dict[str, torch.Tensor]], float]:
    """Return {base weight name: {"A": ..., "B": ...}} and the LoRA scaling factor."""
    file = folder / "adapter_model.safetensors"
    if not file.is_file():
        raise SystemExit(f"{file} not found")
    if file.stat().st_size < 1024:
        raise SystemExit(f"{file} is only a Git LFS pointer. Run: git lfs install && git lfs pull")
    cfg = json.loads((folder / "adapter_config.json").read_text())
    if cfg.get("use_dora") or cfg.get("use_rslora") or cfg.get("rank_pattern") or cfg.get("alpha_pattern"):
        raise SystemExit("This script only merges plain LoRA adapters")
    lora: dict[str, dict[str, torch.Tensor]] = {}
    with safe_open(str(file), "pt") as f:
        for key in f.keys():
            module, part = key.removeprefix(PREFIX).rsplit(".lora_", 1)  # part: "A.weight" or "B.weight"
            lora.setdefault(module + ".weight", {})[part[0]] = f.get_tensor(key)
    return lora, cfg["lora_alpha"] / cfg["r"]


def merge_tensor(weight: torch.Tensor, ab: dict[str, torch.Tensor], scale: float) -> torch.Tensor:
    """weight + scale * B @ A, rounded once at the end like PEFT's merge_and_unload on the CPU."""
    delta = (ab["B"].float() @ ab["A"].float()) * scale
    if delta.shape != weight.shape:
        raise SystemExit(f"Shape mismatch: base {tuple(weight.shape)}, adapter {tuple(delta.shape)}")
    return (weight.float() + delta).to(weight.dtype)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="RLinf/Lento-1.0", help="Lento 1.0: local folder or Hugging Face id")
    ap.add_argument("--adapter", type=Path, default=REPO / "checkpoints" / "lento-dex-v2-adapter")
    ap.add_argument("--out", type=Path, required=True, help="new folder for the merged model")
    a = ap.parse_args()

    lora, scale = load_adapter(a.adapter)
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"{a.out} is not empty")
    base = Path(a.base)
    if not base.is_dir():
        from huggingface_hub import snapshot_download

        base = Path(snapshot_download(a.base))
    if a.out.resolve() == base.resolve():
        raise SystemExit("--out must not be the base model folder")

    shards = sorted(base.glob("*.safetensors"))
    names = set()
    for shard in shards:
        with safe_open(str(shard), "pt") as f:
            names.update(f.keys())
    missing = sorted(set(lora) - names)
    if missing:
        raise SystemExit(f"{len(missing)} adapter layers are not in {base}, e.g. {missing[0]}. Is this Lento 1.0?")

    a.out.mkdir(parents=True, exist_ok=True)
    for file in base.iterdir():  # config, tokenizer, chat template, weight index
        if file.is_file() and file.suffix != ".safetensors" and not file.name.startswith("."):
            shutil.copy(file, a.out / file.name)
    done = 0
    for i, shard in enumerate(shards, 1):
        with safe_open(str(shard), "pt") as f:
            tensors = {k: f.get_tensor(k) for k in f.keys()}
            meta = f.metadata() or {"format": "pt"}
        for k in tensors.keys() & lora.keys():
            tensors[k] = merge_tensor(tensors[k], lora[k], scale)
            done += 1
        save_file(tensors, str(a.out / shard.name), metadata=meta)
        print(f"[{i}/{len(shards)}] {shard.name}", flush=True)
    print(f"Merged {done} layers into {a.out}")


if __name__ == "__main__":
    main()
