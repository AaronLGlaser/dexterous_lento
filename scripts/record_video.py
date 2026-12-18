"""Record a teacher episode as an mp4, with the current cell captioned in the terminal output.

Usage: python scripts/record_video.py bottle_place 3 wrong_mode outputs/videos/bottle_wrong_mode.mp4
"""
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np

import lento_dex.sim.hand_sim as hs
from lento_dex.teacher.episode import run_episode

task, seed = sys.argv[1], int(sys.argv[2])
perturb = None if sys.argv[3] == "none" else sys.argv[3]
out = Path(sys.argv[4])
out.parent.mkdir(parents=True, exist_ok=True)

FPS, EVERY = 30, int(1 / (30 * 0.002))  # one frame per 1/30 s of sim time
frames, state = [], {"r": None, "n": 0}
orig_step = hs.HandSim.step


def step(self, n=1):
    for _ in range(n):
        orig_step(self, 1)
        state["n"] += 1
        if state["n"] % EVERY == 0:
            if state["r"] is None:
                state["r"] = mujoco.Renderer(self.m, 360, 480)
                state["cam"] = mujoco.MjvCamera()
                state["cam"].lookat[:] = [0.0, 0.0, 0.06]
                state["cam"].distance, state["cam"].azimuth, state["cam"].elevation = 0.75, 150, -30
            state["r"].update_scene(self.d, state["cam"])
            frames.append(state["r"].render())


hs.HandSim.step = step
rec = run_episode(task, seed, perturb=perturb)
print(rec["instruction"], "| perturbation:", perturb, "| success:", rec["success"])
for i, t in enumerate(rec["turns"]):
    print(f"[{i}] {t['cell']}")
imageio.mimwrite(out, frames, fps=FPS, macro_block_size=8)
print("wrote", out, len(frames), "frames")
