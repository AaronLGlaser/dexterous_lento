"""Merge a trained LoRA adapter into Lento-1.0 (BF16, CPU) and save a servable copy."""
import shutil
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText

BASE = Path("/share/aaronleonardglaser-local/Lento-1.0")
adapter, out = Path(sys.argv[1]), Path(sys.argv[2])
model = AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.bfloat16, device_map="cpu")
model = PeftModel.from_pretrained(model, adapter)
n = sum(1 for k in model.state_dict() if "lora_A" in k)
print("LoRA modules loaded:", n, flush=True)
assert n > 0
b = next(p for k, p in model.named_parameters() if "lora_B" in k)
print("lora_B nonzero:", bool(b.abs().sum() > 0), flush=True)
model = model.merge_and_unload()
model.save_pretrained(out, max_shard_size="5GB")
for f in BASE.iterdir():  # tokenizer, processor, chat template, generation config
    if f.suffix in (".json", ".jinja", ".txt") and not f.name.startswith(("model", "config")):
        shutil.copy(f, out / f.name)
# the architecture is unchanged: keep the original config (transformers drops e.g. partial_rotary_factor
# when saving) and copy the MTP head that transformers does not load
import json
from safetensors import safe_open
from safetensors.torch import save_file
shutil.copy(BASE / "config.json", out / "config.json")
ia = json.load(open(BASE / "model.safetensors.index.json"))
ib = json.load(open(out / "model.safetensors.index.json"))
extra = {}
for k, f in ia["weight_map"].items():
    if k not in ib["weight_map"]:
        with safe_open(str(BASE / f), "pt") as h:
            extra[k] = h.get_tensor(k)
if extra:
    save_file(extra, str(out / "model-mtp.safetensors"), metadata={"format": "pt"})
    for k in extra:
        ib["weight_map"][k] = "model-mtp.safetensors"
    json.dump(ib, open(out / "model.safetensors.index.json", "w"), indent=2)
print("copied", len(extra), "extra tensors; saved", out, flush=True)
