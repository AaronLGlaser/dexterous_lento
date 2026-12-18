"""Run one closed-loop teacher episode and record it.

A recorded turn is (images before the cell, the cell, the observation after
it). Observations are the rendered results of each call in the cell, one per
line, exactly as they will be fed back to the policy.
"""

from __future__ import annotations

import json
import traceback
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from lento_dex.ari.spec import DexARI
from lento_dex.sim.backend import SimBackend
from lento_dex.sim.hand_sim import HandSim
from lento_dex.sim.scene import load
from lento_dex.sim.tasks import TASKS, success_report
from lento_dex.teacher.scripted import ScriptedTeacher

PERTURBATIONS = ("shift", "wrong_mode", "underforce")
CAMERAS = ("overhead", "wrist_cam")


def format_observation(entries: list[dict]) -> str:
    """How call results are shown to the policy. TODO(align): match Lento's receipt format."""
    return "\n".join(f"{e['call']} -> {e['result']}" for e in entries)


def _shift_object(sim: HandSim, name: str, rng) -> None:
    m, d = sim.m, sim.d
    j = m.body(name).jntadr[0]
    a, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
    ang = rng.uniform(0, 2 * np.pi)
    d.qpos[a:a + 2] += rng.uniform(0.03, 0.06) * np.array([np.cos(ang), np.sin(ang)])
    d.qvel[v:v + 6] = 0
    mujoco.mj_forward(m, d)


def run_episode(task: str, seed: int, perturb: str | None = "auto", p_perturb: float = 0.25,
                out_dir: Path | None = None, render: bool = False, max_turns: int = 16) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    inst = TASKS[task](rng)
    model, data = load(inst.spec)
    free = [model.body(i).name for i in range(model.nbody)
            if model.body_jntnum[i] == 1 and model.jnt_type[model.body_jntadr[i]] == mujoco.mjtJoint.mjJNT_FREE
            and model.body(i).name != "wrist"]
    sim = HandSim(model, data, target_objects=free)
    sim.step(int(0.2 / sim.dt))  # let objects settle

    if perturb == "auto":
        perturb = str(rng.choice(PERTURBATIONS)) if rng.random() < p_perturb else None
    if perturb == "underforce":
        gid = model.geom(f"{inst.target}_geom").id
        model.geom_friction[gid, 0] *= 0.5
    teacher = ScriptedTeacher(inst, sim, wrong_mode=perturb == "wrong_mode",
                              force="soft" if perturb == "underforce" else None)
    ari = DexARI(SimBackend(sim, inst.descriptions))
    ns = ari.namespace()

    renderer = mujoco.Renderer(model, 240, 320) if render else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    turns, shifted = [], False
    for t in range(max_turns):
        cell = teacher.next_cell()
        if cell is None:
            break
        images = []
        if renderer is not None and out_dir is not None:
            import imageio.v3 as iio
            for cam in CAMERAS:
                renderer.update_scene(data, camera=cam)
                path = out_dir / f"t{t:02d}_{cam}.png"
                iio.imwrite(path, renderer.render())
                images.append(path.name)
        n0 = len(ari.log)
        error = None
        try:
            exec(cell, ns)
        except Exception as e:  # a crashing cell is part of the trajectory
            error = "".join(traceback.format_exception_only(type(e), e)).strip()
        entries = ari.log[n0:]
        teacher.observe(entries)
        obs = format_observation(entries) + (f"\n{error}" if error else "")
        turns.append({"images": images, "cell": cell, "observation": obs})
        # mid-reach disturbance: shove the object right after the first pre-grasp
        if perturb == "shift" and not shifted and teacher.phase == "grasp":
            _shift_object(sim, inst.target, rng)
            shifted = True

    sim.step(int(0.3 / sim.dt))  # let the placed object come to rest
    checks = success_report(sim, inst)
    ok = ari.finished and all(checks.values())
    record = {
        "task": task, "seed": seed, "instruction": inst.instruction, "perturbation": perturb,
        "success": bool(ok), "checks": checks, "n_turns": len(turns), "attempts": teacher.attempts,
        "params": {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in inst.params.items()},
        "turns": turns,
    }
    if out_dir is not None:
        (out_dir / "episode.json").write_text(json.dumps(record, indent=1))
    return record
