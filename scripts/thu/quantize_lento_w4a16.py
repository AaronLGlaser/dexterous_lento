"""Quantize Lento 1.0 to 4-bit weights (W4A16, group size 128) for vLLM on 3090s.

Data-free round-to-nearest quantization with llm-compressor; the output is a
compressed-tensors checkpoint that vLLM serves with Marlin kernels on Ampere.
Only the language model's large linear layers are quantized. Kept in BF16:
the vision encoder, lm_head, the MTP head, and the tiny linear-attention gate
projections (in_proj_a/in_proj_b), whose output size is too small for groups.

Used only to speed up replay-data generation; training uses the BF16 model.
"""
import shutil
import sys
import time
from pathlib import Path

import torch
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import QuantizationModifier
from transformers import AutoModelForImageTextToText

SRC = Path("/share/aaronleonardglaser-local/Lento-1.0")
DST = Path(sys.argv[1] if len(sys.argv) > 1 else "/share/aaronleonardglaser-local/Lento-1.0-W4A16")

t0 = time.time()
model = AutoModelForImageTextToText.from_pretrained(SRC, dtype=torch.bfloat16, device_map="cpu")
print(f"loaded in {time.time() - t0:.0f}s: {type(model).__name__}", flush=True)

recipe = QuantizationModifier(
    targets="Linear",
    scheme="W4A16",
    ignore=[
        "lm_head",
        "re:.*visual.*",
        "re:.*mtp.*",
        "re:.*linear_attn.in_proj_a$",
        "re:.*linear_attn.in_proj_b$",
    ],
)
oneshot(model=model, recipe=recipe)
print(f"quantized after {time.time() - t0:.0f}s", flush=True)

DST.mkdir(parents=True, exist_ok=True)
model.save_pretrained(DST, save_compressed=True)
for name in ("chat_template.jinja", "generation_config.json", "merges.txt", "vocab.json",
             "preprocessor_config.json", "video_preprocessor_config.json",
             "tokenizer.json", "tokenizer_config.json", "LICENSE", "README.md"):
    if (SRC / name).exists():
        shutil.copy2(SRC / name, DST / name)
print(f"saved to {DST} after {time.time() - t0:.0f}s", flush=True)
print("QUANT_OK")
