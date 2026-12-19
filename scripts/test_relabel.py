"""Relabel-as-policy check: random disruptive cells first, then teacher.relabel() drives."""
import collections
import sys
import time

import numpy as np

from lento_dex.rpent_env.allegro_env import AllegroLiberoEnv
from lento_dex.teacher.mini_rpent import Robo

MODES = ["power", "pinch", "tripod", "lateral"]


def noise_cell(rng, env):
    k = rng.integers(4)
    if k == 0:
        d = rng.uniform(-0.08, 0.08, 3); d[2] = rng.uniform(-0.05, 0.08)
        return f"robo.move_delta(dxyz={[round(float(x), 3) for x in d]}, gripper=-1)"
    if k == 1:
        return f"robo.set_grasp(mode='{rng.choice(MODES)}', aperture={rng.uniform(0, 1):.2f})"
    if k == 2:  # a real teacher step, then carry on
        cell, _ = env.teacher.relabel()
        return cell or "pass"
    return "robo.set_grasp(mode=robo.env.sim.ctrl.mode, aperture=0.0)"


def run(task, seed, n_noise, max_cells=16):
    env = AllegroLiberoEnv("allegro_grasp", task, seed, teacher=True, perturb=None)
    rng = np.random.default_rng([seed, task, 5])
    robo = Robo(env, rng)
    sits = []
    for _ in range(n_noise):
        exec(noise_cell(rng, env), {"robo": robo})
    for _ in range(max_cells):
        if env.check_success():
            break
        cell, sit = env.teacher.relabel()
        sits.append(sit)
        if cell is None:
            break
        exec(cell, {"robo": robo})
    ok = env.check_success()
    env.close()
    return ok, sits


t0 = time.time()
res = collections.defaultdict(lambda: [0, 0])
fails = []
for task in (0, 1, 2):
    for seed in range(int(sys.argv[1]) if len(sys.argv) > 1 else 8):
        for n_noise in (0, 1, 3):
            ok, sits = run(task, 3000 + seed, n_noise)
            res[(task, n_noise)][0] += ok
            res[(task, n_noise)][1] += 1
            if not ok:
                fails.append((task, seed, n_noise, sits[-6:]))
for k, (a, b) in sorted(res.items()):
    print(f"task {k[0]} noise {k[1]}: {a}/{b}")
for f in fails[:12]:
    print("FAIL", f)
print(f"{time.time() - t0:.0f}s")
