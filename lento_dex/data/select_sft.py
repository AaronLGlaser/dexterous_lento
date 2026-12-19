"""Pick the training set from converted samples (whole episodes, not single decisions).

Hand episodes: every episode with a recovery (perturbation, replan, retry or more cells than
the clean minimum) is taken first, then clean episodes fill up the budget, balanced over the
three tasks. LIBERO replay samples are added up to a fixed share to limit forgetting.

Usage: python3 -m lento_dex.data.select_sft --teacher sft/teacher --libero sft/libero \
         --budget 2000 --libero-share 0.12 --out sft/train_v1.jsonl
Writes one jsonl whose image paths are made absolute, plus a held-out list of teacher episodes.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path


def _episodes(path: Path) -> dict[str, list[dict]]:
    eps = collections.defaultdict(list)
    for line in open(path / "samples.jsonl"):
        s = json.loads(line)
        for part in s["messages"][1]["content"]:
            if part["type"] == "image":
                part["image"] = str((path / part["image"]).resolve())
        eps[s["run"]].append(s)
    return eps


def _teacher_info(runs_dir: Path, run: str) -> dict:
    info = {"perturb": None, "attempts": 1, "replans": 0}
    try:
        lines = (runs_dir / run / "teacher.jsonl").read_text().splitlines()
        first, last = json.loads(lines[0]), json.loads(lines[-1])
        info.update(perturb=first.get("perturbation"), attempts=last.get("attempts", 1),
                    replans=last.get("replans", 0))
    except (OSError, ValueError, IndexError):
        pass
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--teacher-runs", default=None, help="raw run dirs with teacher.jsonl (default: ../teacher_runs)")
    ap.add_argument("--libero", required=True)
    ap.add_argument("--budget", type=int, default=2000, help="total samples")
    ap.add_argument("--libero-share", type=float, default=0.12)
    ap.add_argument("--holdout", type=int, default=30, help="teacher episodes per task kept out")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    tdir = Path(a.teacher)
    runs_dir = Path(a.teacher_runs) if a.teacher_runs else tdir.resolve().parents[1] / "teacher_runs"

    teacher = _episodes(tdir)
    by_task = collections.defaultdict(list)
    for run in teacher:
        by_task[run.split("_s")[0]].append(run)
    holdout, recover, clean = [], collections.defaultdict(list), collections.defaultdict(list)
    for task, runs in by_task.items():
        rng.shuffle(runs)
        holdout += runs[:a.holdout]
        lens = sorted(len(teacher[r]) for r in runs)
        minimal = lens[len(lens) // 10]
        for r in runs[a.holdout:]:
            i = _teacher_info(runs_dir, r)
            hard = i["perturb"] or i["attempts"] > 1 or i["replans"] > 0 or len(teacher[r]) > minimal + 1
            (recover if hard else clean)[task].append(r)

    n_libero = int(a.budget * a.libero_share)
    n_hand = a.budget - n_libero
    per_task = n_hand // max(1, len(by_task))
    chosen, stats = [], {}
    for task in sorted(by_task):
        got, n = [], 0
        rec, cln = recover[task], clean[task]
        order = []  # alternate recovery / clean episodes; the leftover of the longer list after
        for k in range(max(len(rec), len(cln))):
            order += ([rec[k]] if k < len(rec) else []) + ([cln[k]] if k < len(cln) else [])
        for r in order:
            if n >= per_task:
                break
            got.append(r)
            n += len(teacher[r])
        chosen += got
        stats[task] = {"episodes": len(got), "samples": n,
                       "recovery_eps": sum(1 for r in got if r in set(recover[task]))}

    libero = _episodes(Path(a.libero))
    lib_runs = list(libero)
    rng.shuffle(lib_runs)
    lib_chosen, n = [], 0
    for r in lib_runs:
        if n >= n_libero:
            break
        lib_chosen.append(r)
        n += len(libero[r])
    stats["libero"] = {"episodes": len(lib_chosen), "samples": n}

    samples = [s for r in chosen for s in teacher[r]] + [s for r in lib_chosen for s in libero[r]]
    rng.shuffle(samples)
    out = Path(a.out)
    with open(out, "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    out.with_suffix(".holdout.txt").write_text("\n".join(sorted(holdout)) + "\n")
    print(json.dumps({"total": len(samples), **stats}, indent=1))


if __name__ == "__main__":
    main()
