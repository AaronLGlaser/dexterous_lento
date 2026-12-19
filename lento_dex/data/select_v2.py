"""Training mix for round 2 (after DAgger).

All DAgger samples (teacher labels on states Lento-Dex-v1 reached), fresh teacher episodes
not used for v1 (so the clean behaviour is not forgotten), and a LIBERO share. Held-out
evaluation episodes stay out.

Usage: python3 -m lento_dex.data.select_v2 --sft ../sft --teacher-per-task 300 --libero 300 --out ../sft/train_v2.jsonl
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

from lento_dex.data.select_sft import _episodes, _teacher_info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sft", default="../sft")
    ap.add_argument("--teacher-per-task", type=int, default=300, help="fresh teacher samples per task")
    ap.add_argument("--libero", type=int, default=300, help="LIBERO samples")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    sft = Path(a.sft)
    used = {json.loads(l)["run"] for l in open(sft / "train_v1.jsonl")}
    holdout = set((sft / "train_v1.holdout.txt").read_text().split())
    runs_dir = sft.resolve().parent / "teacher_runs"

    dagger = _episodes(sft / "dagger")
    samples = [s for ss in dagger.values() for s in ss]
    stats = {"dagger": {"episodes": len(dagger), "samples": len(samples)}}

    teacher = _episodes(sft / "teacher")
    by_task = collections.defaultdict(list)
    for run in teacher:
        if run not in used and run not in holdout:
            by_task[run.split("_s")[0]].append(run)
    for task, runs in sorted(by_task.items()):
        rng.shuffle(runs)
        hard = [r for r in runs if (lambda i: i["perturb"] or i["attempts"] > 1 or i["replans"])(_teacher_info(runs_dir, r))]
        easy = [r for r in runs if r not in set(hard)]
        order = [r for pair in zip(hard, easy) for r in pair] + hard[len(easy):] + easy[len(hard):]
        n = k = 0
        for r in order:
            if n >= a.teacher_per_task:
                break
            samples += teacher[r]
            n += len(teacher[r])
            k += 1
        stats[task] = {"episodes": k, "samples": n, "available": len(runs)}

    libero = _episodes(sft / "libero")
    lib_runs = sorted(libero, key=lambda r: (r in used, rng.random()))  # unused episodes first
    n = k = 0
    for r in lib_runs:
        if n >= a.libero:
            break
        samples += libero[r]
        n += len(libero[r])
        k += 1
    stats["libero"] = {"episodes": k, "samples": n}

    rng.shuffle(samples)
    with open(a.out, "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    print(json.dumps({"total": len(samples), **stats}))


if __name__ == "__main__":
    main()
