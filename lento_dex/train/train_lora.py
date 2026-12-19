"""BF16 LoRA fine-tuning of Lento-1.0 on 8 GPUs (FSDP2, one sample per GPU per micro-step).

Launch: torchrun --nproc-per-node 8 -m lento_dex.train.train_lora --data train.jsonl [--data-root DIR] --out DIR

Memory plan per 24 GB GPU:
  * frozen base weights sharded over 8 GPUs (~7 GB each), gathered one decoder layer at a time;
  * activation checkpointing per decoder layer, and the saved layer inputs (~200 MB each at
    20k tokens x 64 layers) are kept in pinned host memory instead of on the GPU;
  * logits only at the ~100 target positions (full logits at 20k x 248k would be ~10 GB);
  * LoRA weights in fp32 (sharded with their own FSDP group per layer), computed in bf16.

Prompt rendering matches how vLLM served Lento for the recordings: the chat template with the
`python` tool and enable_thinking=False (empty <think></think> block). Loss is only on the
assistant's tool call (<tool_call> ... <|im_end|>).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from pathlib import Path

import torch
import torch.distributed as dist
from PIL import Image

MODEL = "/share/aaronleonardglaser-local/Lento-1.0"
LORA_TARGETS = r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate|up|down)_proj)"


def log(*a):
    if int(os.environ.get("RANK", 0)) == 0:
        print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------------------- data

class Encoder:
    def __init__(self, processor, root: Path, max_tokens: int):
        self.p, self.root, self.max_tokens = processor, root, max_tokens
        self.tok = processor.tokenizer

    def __call__(self, s: dict) -> dict | None:
        sys_msg, user, asst = s["messages"]
        images, content = [], []
        for x in user["content"]:
            if x["type"] == "text":
                content.append({"type": "text", "text": x["text"]})
            else:
                images.append(Image.open(self.root / x["image"]).convert("RGB"))
                content.append({"type": "image"})
        msgs = [{"role": "system", "content": sys_msg["content"]}, {"role": "user", "content": content},
                {"role": "assistant", "content": "", "tool_calls": asst["tool_calls"]}]
        kw = dict(tools=s["tools"], tokenize=False, enable_thinking=False)
        full = self.p.apply_chat_template(msgs, **kw)
        prompt = self.p.apply_chat_template(msgs[:2], add_generation_prompt=True, **kw)
        assert full.startswith(prompt), "chat template is not prefix-stable"
        target = full[len(prompt):].rstrip("\n")  # ends with <|im_end|>
        full = prompt + target
        enc = self.p(text=[full], images=images or None, return_tensors="pt")
        ids = enc["input_ids"][0]
        tgt = self.tok(target, add_special_tokens=False)["input_ids"]
        n = len(tgt)
        if ids[-n:].tolist() != tgt:
            raise ValueError("target tokens do not line up with the end of the sequence")
        if len(ids) > self.max_tokens:
            return None
        enc["n_target"] = n
        return enc


# ---------------------------------------------------------------------------- model

def build_model(args, rank: int):
    from accelerate import init_empty_weights
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig, AutoModelForImageTextToText

    cfg = AutoConfig.from_pretrained(MODEL)
    lcfg = LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, target_modules=LORA_TARGETS,
                      bias="none")
    with init_empty_weights(include_buffers=False):
        model = AutoModelForImageTextToText.from_config(cfg, dtype=torch.bfloat16, attn_implementation="sdpa")
    buffers = {n: b.clone() for n, b in model.named_buffers()}
    torch.manual_seed(0)
    model = get_peft_model(model, lcfg)
    full_sd = {}
    if rank == 0:  # one CPU copy of the real weights, broadcast after sharding
        cpu = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cpu",
                                                          attn_implementation="sdpa")
        torch.manual_seed(0)
        cpu = get_peft_model(cpu, lcfg)
        full_sd = cpu.state_dict()
        for k, v in full_sd.items():  # LoRA in fp32
            if "lora_" in k:
                full_sd[k] = v.float()
    for n, p in model.named_parameters():
        p.requires_grad_("lora_" in n)
        if "lora_" in n:
            p.data = p.data.float()
    return model, full_sd, buffers


def shard(model, full_sd, buffers, device):
    from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    bf16 = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    inner = model.base_model.model
    layers = inner.model.language_model.layers
    for layer in layers:
        lora = [m for n, m in layer.named_modules() if n.endswith(("lora_A.default", "lora_B.default"))]
        if lora:
            fully_shard(lora, mp_policy=bf16, reshard_after_forward=True)
        fully_shard(layer, reshard_after_forward=True)
    fully_shard(inner.model.visual)
    fully_shard(inner.model.language_model.embed_tokens)
    fully_shard(inner.lm_head)
    fully_shard(model)
    model.to_empty(device=device)
    set_model_state_dict(model, full_sd, options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True,
                                                                  strict=False))
    del full_sd
    with torch.no_grad():
        for n, b in model.named_buffers():
            if n in buffers:
                b.copy_(buffers[n].to(device))
            elif n.replace("base_model.model.", "", 1) in buffers:
                b.copy_(buffers[n.replace("base_model.model.", "", 1)].to(device))
    inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    inner.config.use_cache = False
    return model


def save_adapter(model, out: Path, rank: int, step: int):
    """Gather only the LoRA tensors (same order on every rank) and write a PEFT adapter."""
    lora = {}
    for n, p in model.named_parameters():
        if "lora_" in n:
            t = p.full_tensor() if hasattr(p, "full_tensor") else p.detach()
            if rank == 0:
                lora[n.replace(".default", "")] = t.detach().to(torch.bfloat16).cpu().contiguous()
            del t
    if rank == 0:
        from safetensors.torch import save_file
        d = out / f"adapter_step{step}"
        d.mkdir(parents=True, exist_ok=True)
        save_file(lora, str(d / "adapter_model.safetensors"))
        model.peft_config["default"].save_pretrained(str(d))
        log(f"saved {len(lora)} LoRA tensors to {d}")
    dist.barrier()


# ---------------------------------------------------------------------------- train

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, action="append", help="samples.jsonl (repeatable)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--accum", type=int, default=2, help="micro-steps per optimizer step (per GPU)")
    ap.add_argument("--max-tokens", type=int, default=26000)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N optimizer steps (speed test)")
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--no-offload", action="store_true", help="keep checkpointed activations on GPU")
    ap.add_argument("--resume", default=None, help="adapter_stepN dir: load its LoRA weights and skip N steps")
    ap.add_argument("--init-adapter", default=None, help="start from these LoRA weights (new run, step 0)")
    args = ap.parse_args()

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(MODEL)
    samples = []
    for path in args.data:
        root = Path(path).parent
        samples += [(json.loads(l), root) for l in open(path)]
    random.Random(0).shuffle(samples)
    per_rank = samples[rank::world]
    n_micro = min(len(s) for s in (samples[r::world] for r in range(world)))
    total_steps = max(1, int(n_micro * args.epochs) // args.accum)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    log(f"{len(samples)} samples, {world} GPUs, {total_steps} optimizer steps of {world * args.accum} samples")

    t0 = time.time()
    model, full_sd, buffers = build_model(args, rank)
    model = shard(model, full_sd, buffers, device)
    del full_sd, buffers  # rank 0 would otherwise keep a 55 GB CPU copy of the model
    import gc
    gc.collect()
    start_step = 0
    if args.resume or args.init_adapter:
        from safetensors.torch import load_file
        from torch.distributed.tensor import distribute_tensor
        src = args.resume or args.init_adapter
        saved = load_file(str(Path(src) / "adapter_model.safetensors"))
        n_loaded = 0
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "lora_" not in n:
                    continue
                full = saved[n.replace(".default", "")].to(device=device, dtype=p.dtype)
                p.copy_(distribute_tensor(full, p.device_mesh, p.placements) if hasattr(p, "device_mesh") else full)
                n_loaded += 1
        if args.resume:
            start_step = int(re.search(r"step(\d+)", str(args.resume)).group(1))
        log(f"loaded {n_loaded} LoRA tensors from {src}, starting after step {start_step}")
        del saved
    params = [p for p in model.parameters() if p.requires_grad]
    n_lora = sum(p.numel() for p in params)  # DTensor.numel() is the global size
    log(f"model ready in {time.time() - t0:.0f}s, ~{n_lora / 1e6:.0f}M LoRA params, "
        f"mem {torch.cuda.memory_allocated() / 2**30:.1f} GB")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.99))
    warm = max(1, total_steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))

    enc = {r: Encoder(proc, r, args.max_tokens) for r in {root for _, root in samples}}
    model.train()
    it, step, t_step = start_step * args.accum, start_step, time.time()
    for _ in range(start_step):
        sched.step()
    hist = []
    while step < total_steps:
        loss_sum = torch.zeros((), device=device)
        tok_sum = torch.zeros((), device=device)
        for _ in range(args.accum):
            b = None
            while b is None:  # skip samples that are too long
                s, root = per_rank[it % len(per_rank)]
                it += 1
                b = enc[root](s)
            n = b.pop("n_target")
            ids = b["input_ids"].to(device)
            L = ids.shape[1]
            keep = torch.arange(L - n - 1, L - 1, device=device)  # positions predicting the targets
            inputs = {k: v.to(device) for k, v in b.items()}
            if "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(torch.bfloat16)
            ctx = torch.autograd.graph.save_on_cpu(pin_memory=True) if not args.no_offload else torch.enable_grad()
            with ctx:
                outp = model(**inputs, logits_to_keep=keep, use_cache=False)
            logits = outp.logits[0].float()
            loss = torch.nn.functional.cross_entropy(logits, ids[0, L - n:], reduction="sum")
            (loss / (n * args.accum)).backward()
            del outp, logits, inputs, b
            if hasattr(torch._C, "_host_emptyCache"):  # hand cached pinned buffers back to the OS
                torch._C._host_emptyCache()
            loss_sum += loss.detach()
            tok_sum += n
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        dist.all_reduce(loss_sum)
        dist.all_reduce(tok_sum)
        dt = time.time() - t_step
        t_step = time.time()
        tl = (loss_sum / tok_sum).item()
        hist.append({"step": step, "loss": tl, "sec": dt, "lr": sched.get_last_lr()[0]})
        log(f"step {step}/{total_steps} loss {tl:.4f} gnorm {float(gn.full_tensor() if hasattr(gn, 'full_tensor') else gn):.3f} "
            f"{dt:.1f}s ({dt / (world * args.accum):.2f}s/sample) peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
        if rank == 0:
            with open(out / "train_log.jsonl", "a") as f:
                f.write(json.dumps(hist[-1]) + "\n")
        if step == 1 or step % args.save_every == 0 or step == total_steps:
            save_adapter(model, out, rank, step)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
