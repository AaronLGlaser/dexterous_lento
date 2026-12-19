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
print("saved", out, flush=True)
