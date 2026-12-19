"""Local stand-in for RPent + Molmo, to test teacher cells without the GPU server.

Robo mimics Lento's LIBERO toolkit surface closely enough for the teacher:
the same keyword API and the same servo loops as robots/libero/lento/motion.py
(step clips, tolerances, the / 0.10 rotation scaling). Molmo is faked: it
points at the top centre of the named object (or the pad) plus a few mm of
noise. Real runs on the server go through RPent and real Molmo instead.
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

ROT_ACTION_SCALE = 0.10


def _quat_err_rotvec(q_goal_xyzw, q_cur_xyzw) -> np.ndarray:
    def wxyz(q):
        return np.array([q[3], q[0], q[1], q[2]], float)
    qg, qc = wxyz(q_goal_xyzw), wxyz(q_cur_xyzw)
    qc_inv = np.array([qc[0], -qc[1], -qc[2], -qc[3]])
    qe = np.zeros(4)
    mujoco.mju_mulQuat(qe, qg, qc_inv)  # goal * cur^-1 (world frame error)
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, qe, 1.0)
    return v


class FakeMolmo:
    def __init__(self, env, rng, noise: float = 0.004):
        self.env, self.rng, self.noise = env, rng, noise

    def point(self, query: str) -> np.ndarray:
        env = self.env
        if "pad" in query:
            p = np.array([*env.inst.pad_pos, 0.0])
        else:
            t = env.teacher
            p = np.array([*t._obj_pos()[:2], t._top_z()])
        p[:2] += self.rng.normal(0.0, self.noise, 2)
        return p


class Robo:
    def __init__(self, env, rng):
        self.env, self.molmo = env, FakeMolmo(env, rng)
        self.log: list[dict] = []
        self.finished = False

    def _done(self) -> bool:
        return self.env._terminated or self.env._truncated

    def _step(self, a) -> None:
        self.env.step(a)

    def _res(self, name: str, ok: bool, **kw) -> dict[str, Any]:
        r = {"result": {"status": "completed" if ok else "execution_failed", "name": name, **kw},
             "state": {}}
        self.log.append({"call": name, **r["result"]})
        return r

    @staticmethod
    def _grip(g) -> float:
        return 0.0 if g == "hold" else float(g)

    # --- primitives (keyword API as in Lento) ---------------------------
    def ground(self, query: str, camera: str = "agentview", explanation: str | None = None):
        return self._res("ground", True, xyz=self.molmo.point(query).tolist())

    def move_pose(self, target: dict | None = None, quaternion_xyzw=None, target_pitch=None,
                  target_yaw=None, gripper="hold", max_steps=None, tol=0.012, step_clip=None,
                  explanation=None, **_):
        env = self.env
        cur = env.raw_obs()["robot0_eef_pos"]
        goal = cur.copy() if target is None else self.molmo.point(target["query"]) + np.asarray(
            target.get("offset_xyz", [0, 0, 0]), float)
        g = self._grip(gripper)
        if quaternion_xyzw is None:
            max_steps, step_clip = max_steps or 80, step_clip or 0.025
            for _ in range(max_steps):
                diff = goal - env.raw_obs()["robot0_eef_pos"]
                if np.linalg.norm(diff) < tol or self._done():
                    break
                a = np.zeros(7)
                a[:3] = np.clip(np.clip(diff, -step_clip, step_clip) / 0.05, -1, 1)
                a[6] = g
                self._step(a)
            dist = float(np.linalg.norm(goal - env.raw_obs()["robot0_eef_pos"]))
            return self._res("move_pose", dist <= tol, final_dist_m=dist)
        max_steps, step_clip = max_steps or 150, step_clip or 0.02
        for _ in range(max_steps):
            raw = env.raw_obs()
            diff = goal - raw["robot0_eef_pos"]
            err = _quat_err_rotvec(quaternion_xyzw, raw["robot0_eef_quat"])
            if (np.linalg.norm(diff) < tol and np.linalg.norm(err) < 0.05) or self._done():
                break
            a = np.zeros(7)
            a[:3] = np.clip(np.clip(diff, -step_clip, step_clip) / 0.05, -1, 1)
            n = float(np.linalg.norm(err))
            a[3:6] = np.clip(err * min(1.0, 0.08 / max(n, 1e-12)) / ROT_ACTION_SCALE, -1, 1)
            a[6] = g
            self._step(a)
        raw = env.raw_obs()
        dist = float(np.linalg.norm(goal - raw["robot0_eef_pos"]))
        ang = float(np.linalg.norm(_quat_err_rotvec(quaternion_xyzw, raw["robot0_eef_quat"])))
        return self._res("move_pose", dist <= tol and ang <= 0.05, final_dist_m=dist,
                         final_orientation_error_rad=ang)

    def move_delta(self, dxyz=None, gripper="hold", step_clip=0.008, tol=0.003, max_steps=120,
                   explanation=None, **_):
        env = self.env
        goal = env.raw_obs()["robot0_eef_pos"] + np.asarray(dxyz if dxyz is not None else [0, 0, 0], float)
        g = self._grip(gripper)
        for _ in range(max_steps):
            diff = goal - env.raw_obs()["robot0_eef_pos"]
            if np.linalg.norm(diff) < tol or self._done():
                break
            a = np.zeros(7)
            a[:3] = np.clip(np.clip(diff, -step_clip, step_clip) / 0.05, -1, 1)
            a[6] = g
            self._step(a)
        dist = float(np.linalg.norm(goal - env.raw_obs()["robot0_eef_pos"]))
        return self._res("move_delta", dist <= tol, final_dist_m=dist)

    def set_grasp(self, mode: str, aperture: float = 0.0, force: str = "medium", explanation=None):
        out = self.env.set_grasp(mode, aperture, force)
        return self._res("set_grasp", True, **out["receipt"])

    def finish(self, status: str, summary: str = "", explanation=None):
        ok = status == "success" and self.env.check_success()
        self.finished = self.finished or ok
        return self._res("finish", ok, requested=status)


def run_teacher_episode(suite: str, task: int, seed: int, max_cells: int = 20,
                        perturb: str | None = "auto") -> dict[str, Any]:
    from lento_dex.rpent_env.allegro_env import AllegroLiberoEnv

    env = AllegroLiberoEnv(suite, task, seed, teacher=True, perturb=perturb)
    robo = Robo(env, np.random.default_rng([seed, task, 99]))
    cells, errors = [], []
    for _ in range(max_cells):
        cell = env.teacher.next_cell()
        cells.append(cell)
        try:
            exec(cell, {"robo": robo})
        except Exception as e:  # noqa: BLE001 - a crashing cell is a teacher bug worth seeing
            errors.append(f"{type(e).__name__}: {e}")
        if robo.finished or env.teacher.done and "finish(" in cell:
            break
    rec = {"task": env.task_name, "seed": seed, "perturbation": env.perturbation,
           "success": bool(robo.finished), "checks": env.success_report(), "cells": cells,
           "errors": errors, **env.teacher.summary()}
    env.close()
    return rec
