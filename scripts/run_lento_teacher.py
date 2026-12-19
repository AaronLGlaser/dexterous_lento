"""Local teacher benchmark with the mini RPent stand-in: success rate per task."""

import argparse
import collections
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lento_dex.teacher.mini_rpent import run_teacher_episode  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--episodes", type=int, default=10, help="per task")
ap.add_argument("--perturb", default="auto", help="auto | none | shift | wrong_mode | underforce")
ap.add_argument("--out", default=None)
a = ap.parse_args()
perturb = None if a.perturb == "none" else a.perturb
stats, recs = collections.defaultdict(lambda: [0, 0]), []
t0 = time.time()
for task in range(3):
    for seed in range(a.episodes):
        r = run_teacher_episode("allegro_grasp", task, 1000 + seed, perturb=perturb)
        key = (r["task"], r["perturbation"])
        stats[key][0] += r["success"]
        stats[key][1] += 1
        recs.append(r)
        if not r["success"]:
            print("FAIL", r["task"], r["seed"], r["perturbation"], r["checks"], r["phase"],
                  "attempts", r["attempts"], r["errors"][:1])
for k, (s, n) in sorted(stats.items(), key=str):
    print(f"{k[0]:13s} {str(k[1]):11s} {s}/{n}")
tot = sum(s for s, _ in stats.values()), sum(n for _, n in stats.values())
print(f"total {tot[0]}/{tot[1]}  ({time.time() - t0:.0f}s)")
if a.out:
    Path(a.out).write_text(json.dumps(recs, indent=1))
