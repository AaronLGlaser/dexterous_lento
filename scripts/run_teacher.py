"""Run the scripted teacher and report success rates.

Usage:
  python scripts/run_teacher.py --episodes 20                    # all tasks, stats only
  python scripts/run_teacher.py --task peg_place --episodes 3 --render --out outputs/teacher
  python scripts/run_teacher.py --episodes 200 --workers 64 --out data/rollouts   # on the server
"""

from __future__ import annotations

import argparse
import collections
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from lento_dex.sim.tasks import TASKS
from lento_dex.teacher.episode import run_episode


def _job(args):
    task, seed, perturb, out, render = args
    out_dir = Path(out) / f"{task}_{seed:06d}" if out else None
    try:
        r = run_episode(task, seed, perturb=perturb, out_dir=out_dir, render=render)
        return {k: r[k] for k in ("task", "seed", "perturbation", "success", "checks", "n_turns", "attempts")}
    except Exception as e:
        return {"task": task, "seed": seed, "perturbation": perturb, "success": False, "error": repr(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASKS), action="append")
    ap.add_argument("--episodes", type=int, default=10, help="per task")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--perturb", default="auto", help="auto | none | shift | wrong_mode | underforce")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out")
    ap.add_argument("--render", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    perturb = None if a.perturb == "none" else a.perturb
    jobs = [(t, a.seed + k, perturb, a.out, a.render) for t in (a.task or list(TASKS)) for k in range(a.episodes)]
    t0 = time.time()
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            results = list(ex.map(_job, jobs, chunksize=1))
    else:
        results = [_job(j) for j in jobs]
    stats = collections.defaultdict(lambda: [0, 0])
    for r in results:
        for key in (r["task"], f"{r['task']}/{r['perturbation'] or 'clean'}"):
            stats[key][0] += r["success"]
            stats[key][1] += 1
        if "error" in r:
            print("ERROR", r)
        elif not r["success"] and a.verbose:
            print("FAIL", r["task"], r["seed"], r["perturbation"], "attempts", r["attempts"],
                  {k: v for k, v in r["checks"].items() if not v})
    for k in sorted(stats):
        s, n = stats[k]
        print(f"{k:32s} {s:4d}/{n:<4d} {100 * s / n:5.1f}%")
    total = sum(r["success"] for r in results)
    print(f"TOTAL {total}/{len(results)} = {100 * total / len(results):.1f}%  ({time.time() - t0:.0f}s)")
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "summary.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
