"""Re-render a recorded RPent hand episode in high resolution.

RPent logs every primitive call with its resolved targets (code_policy/calls.jsonl):
positions, hand orientation, grasp mode/aperture/force. This script resets the same
seed and re-executes those calls with the same servo rules, rendering a 3/4 view plus
the overhead and wrist cameras, with the current call and its explanation as caption.

Contacts are chaotic, so a replay can drift from the original run in the last
millimetres; motions and grasp choices are exactly the recorded ones.

Usage: python scripts/render_replay.py RUN_DIR [RUN_DIR ...] --out videos/hd
       (RUN_DIR named like allegro_grasp_t<task>_s<seed>, containing code_policy/calls.jsonl)
"""

from __future__ import annotations

import argparse
import json
import re
import textwrap
from pathlib import Path

import imageio.v3 as iio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from lento_dex.rpent_env.allegro_env import AllegroLiberoEnv
from lento_dex.teacher.mini_rpent import ROT_ACTION_SCALE, _quat_err_rotvec

MAIN, SIDE, BAR = 640, 320, 96
FPS = 30


class Recorder:
    def __init__(self, env: AllegroLiberoEnv):
        self.env, self.frames, self.caption, self.status = env, [], "", ""
        self.main = mujoco.Renderer(env.sim.m, MAIN, MAIN)
        self.side = mujoco.Renderer(env.sim.m, SIDE, SIDE)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.lookat[:] = [0.0, 0.0, 0.08]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 0.75, 145.0, -28.0
        self.last_t = -1.0
        try:
            self.font = ImageFont.truetype("arial.ttf", 17)
            self.small = ImageFont.truetype("arial.ttf", 14)
        except OSError:
            self.font = self.small = ImageFont.load_default()
        sim = env.sim
        orig = sim.step

        def step(n: int = 1):  # hook: grab a frame every 1/FPS s of sim time, also inside grasps
            for _ in range(int(n)):
                orig(1)
                if sim.d.time - self.last_t >= 1.0 / FPS:
                    self.grab()
        sim.step = step

    def grab(self):
        d = self.env.sim.d
        self.last_t = d.time
        self.main.update_scene(d, camera=self.cam)
        big = self.main.render()
        self.side.update_scene(d, camera="overhead")
        top = self.side.render()
        self.side.update_scene(d, camera="wrist_cam")
        wrist = self.side.render()
        img = np.zeros((MAIN + BAR, MAIN + SIDE, 3), np.uint8)
        img[:MAIN, :MAIN] = big
        img[:SIDE, MAIN:] = top
        img[SIDE:MAIN, MAIN:] = wrist
        im = Image.fromarray(img)
        dr = ImageDraw.Draw(im)
        dr.text((MAIN + 8, 6), "overhead camera", fill=(255, 255, 255), font=self.small)
        dr.text((MAIN + 8, SIDE + 6), "wrist camera", fill=(255, 255, 255), font=self.small)
        dr.text((10, 8), self.status, fill=(255, 255, 255), font=self.font)
        y = MAIN + 8
        for line in textwrap.wrap(self.caption, 105)[:4]:
            dr.text((10, y), line, fill=(230, 230, 230), font=self.small)
            y += 20
        self.frames.append(np.asarray(im))


def _servo(env, rec, goal, quat, gripper, step_clip, tol, max_steps):
    g = 0.0 if gripper in (None, "hold") else float(gripper)
    for _ in range(int(max_steps)):
        raw = env.raw_obs()
        diff = goal - raw["robot0_eef_pos"]
        err = np.zeros(3) if quat is None else _quat_err_rotvec(quat, raw["robot0_eef_quat"])
        if (np.linalg.norm(diff) < tol and np.linalg.norm(err) < 0.05) or env._terminated:
            break
        a = np.zeros(7)
        a[:3] = np.clip(np.clip(diff, -step_clip, step_clip) / 0.05, -1, 1)
        n = float(np.linalg.norm(err))
        if n > 0:
            a[3:6] = np.clip(err * min(1.0, 0.08 / n) / ROT_ACTION_SCALE, -1, 1)
        a[6] = g
        env.step(a)


def replay(run: Path, out: Path, label: str = "Lento-Dex-v1") -> Path:
    m = re.search(r"(allegro_\w+?)_t(\d+)_s(\d+)", run.name)
    suite, task, seed = m.group(1), int(m.group(2)), int(m.group(3))
    calls = [json.loads(l) for l in open(run / "code_policy" / "calls.jsonl")]
    try:
        success = json.loads((run / "result.json").read_text()).get("environment_success")
    except OSError:
        success = None  # episode cut off by the time limit
    env = AllegroLiberoEnv(suite, task, seed, teacher=False)
    rec = Recorder(env)
    task_txt = env.inst.instruction
    rec.caption = f"Task: {task_txt}"
    rec.status = f"{label}  |  {run.name}"
    for _ in range(20):
        rec.grab()
    for c in calls:
        tool, args = c["tool"], c.get("arguments") or {}
        res = ((c.get("result") or {}).get("result") or {})
        ex, nat = res.get("execution") or {}, res.get("native_arguments") or {}
        expl = args.get("explanation") or ""
        shown = {k: v for k, v in args.items() if k != "explanation"}
        rec.status = f"{label}  |  cell {c['cell']}  |  {tool}"
        rec.caption = f"{tool}({', '.join(f'{k}={v}' for k, v in shown.items())})" + (f"  --  {expl}" if expl else "")
        if tool == "set_grasp":
            env.set_grasp(args.get("mode", env.sim.ctrl.mode), float(args.get("aperture", 0.0)),
                          args.get("force", "medium"))
        elif tool in ("move_pose", "move_delta") and ex:
            goal = np.asarray(ex.get("target_xyz") or ex.get("final_eef_pos"), float)
            quat = args.get("quaternion_xyzw") if tool == "move_pose" else None
            dflt = (0.02 if quat is not None else 0.025, 0.012, 150 if quat is not None else 80) \
                if tool == "move_pose" else (0.008, 0.003, 120)
            _servo(env, rec, goal, quat, nat.get("gripper", args.get("gripper", "hold")),
                   nat.get("step_clip") or dflt[0], nat.get("tol") or dflt[1], nat.get("max_steps") or dflt[2])
        else:
            for _ in range(15):
                rec.grab()
        for _ in range(6):
            rec.grab()
    done = env.check_success()
    verdict = {True: "SUCCESS", False: "FAILED", None: "TIME LIMIT (cut off)"}[success]
    rec.status = f"{label}  |  original run: {verdict}  |  replay: {'success' if done else 'no success'}"
    rec.caption = f"Task: {task_txt}"
    for _ in range(45):
        rec.grab()
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{label.replace(' ', '_')}_{run.name}_{verdict.split()[0].lower()}.mp4"
    iio.imwrite(path, np.stack(rec.frames), fps=FPS, codec="libx264", quality=8)
    print(f"{path}: {len(rec.frames)} frames, original={verdict}, replay success={done}")
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="videos/hd")
    ap.add_argument("--label", default="Lento-Dex-v1")
    a = ap.parse_args()
    for r in a.runs:
        replay(Path(r), Path(a.out), a.label)


if __name__ == "__main__":
    main()
