"""Benchmark tasks with domain randomization.

Each task is "put the <object> on the green pad". Tasks differ in object
geometry and therefore in the right grasp (mode, approach, force). A sampled
TaskInstance carries the scene, natural-language descriptions for ground(),
and the privileged grasp parameters the scripted teacher uses.

Lateral (thin card) is not in the set yet; it needs its own edge-overhang
setup.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lento_dex.sim.scene import ObjectSpec, SceneSpec

COLORS = {
    "red": (0.85, 0.15, 0.15, 1), "blue": (0.15, 0.35, 0.85, 1), "yellow": (0.95, 0.8, 0.1, 1),
    "orange": (0.95, 0.5, 0.1, 1), "purple": (0.55, 0.2, 0.75, 1), "white": (0.92, 0.92, 0.92, 1),
    "black": (0.1, 0.1, 0.1, 1), "pink": (0.95, 0.45, 0.7, 1),
}
PAD_RGBA = (0.2, 0.75, 0.3, 0.6)
PAD_RADIUS = 0.05


@dataclass
class TaskInstance:
    task: str
    instruction: str
    spec: SceneSpec
    target: str  # body name of the object to move
    target_desc: str
    descriptions: dict[str, str]
    pad_pos: np.ndarray
    # privileged grasp plan for the teacher
    mode: str
    force: str
    approach: str
    yaw: float
    grasp_z: float  # TCP height for grasping (m)
    place_z: float  # TCP height when releasing on the pad (m)
    rest_z: float  # object centre height when resting upright on the table
    upright: bool  # success requires the object to stay upright
    params: dict = field(default_factory=dict)


def _xy(rng, lo=(-0.05, -0.16), hi=(0.12, 0.16)) -> np.ndarray:
    return rng.uniform(lo, hi)


def _place_far(rng, taken: list[np.ndarray], min_d: float, tries: int = 200) -> np.ndarray:
    for _ in range(tries):
        p = _xy(rng)
        if all(np.linalg.norm(p - t) >= min_d for t in taken):
            return p
    raise RuntimeError("could not place object")


def _yaw_quat(yaw: float) -> tuple[float, float, float, float]:
    return (float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2)))


def _pad(p: np.ndarray) -> ObjectSpec:
    return ObjectSpec("pad", "cylinder", (PAD_RADIUS, 0.001), (p[0], p[1], 0.001), rgba=PAD_RGBA,
                      free=False, collide=False)


def _scene(rng, objects: list[ObjectSpec]) -> SceneSpec:
    light = (rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), -1.0)
    return SceneSpec(objects=objects, light_dir=light)


def _color(rng, exclude=()) -> str:
    return str(rng.choice([c for c in COLORS if c not in exclude]))


# ---------------------------------------------------------------- tasks
def bottle_place(rng) -> TaskInstance:
    """Heavy upright bottle -> power side grasp."""
    r, hh = rng.uniform(0.026, 0.034), rng.uniform(0.07, 0.09)
    color = _color(rng)
    p = _xy(rng, lo=(-0.02, -0.12), hi=(0.10, 0.12))
    pad = _place_far(rng, [p], 0.18)
    obj = ObjectSpec("bottle", "cylinder", (r, hh), (p[0], p[1], hh), mass=rng.uniform(0.2, 0.6),
                     friction=rng.uniform(0.7, 1.2), rgba=COLORS[color])
    return TaskInstance(
        task="bottle_place", instruction=f"put the {color} bottle on the green pad",
        spec=_scene(rng, [obj, _pad(pad)]), target="bottle", target_desc=f"{color} bottle",
        descriptions={"bottle": f"{color} bottle", "pad": "green pad"}, pad_pos=pad,
        mode="power", force="firm", approach="side", yaw=0.0,
        grasp_z=max(hh, 0.07), place_z=max(hh, 0.07) + 0.01, rest_z=hh, upright=True,
        params={"radius": r, "half_height": hh, "mass": obj.mass, "friction": obj.friction},
    )


def peg_place(rng) -> TaskInstance:
    """Small thin peg -> pinch from the top."""
    r, hh = rng.uniform(0.006, 0.010), rng.uniform(0.02, 0.03)
    color = _color(rng)
    p = _xy(rng)
    pad = _place_far(rng, [p], 0.16)
    obj = ObjectSpec("peg", "cylinder", (r, hh), (p[0], p[1], hh), mass=rng.uniform(0.01, 0.05),
                     friction=rng.uniform(0.7, 1.2), rgba=COLORS[color])
    gz = max(hh, 0.018)  # pinch at the centre of mass: least tipping torque
    return TaskInstance(
        task="peg_place", instruction=f"put the {color} peg on the green pad",
        spec=_scene(rng, [obj, _pad(pad)]), target="peg", target_desc=f"{color} peg",
        descriptions={"peg": f"{color} peg", "pad": "green pad"}, pad_pos=pad,
        mode="pinch", force="medium", approach="top", yaw=0.0,
        grasp_z=gz, place_z=gz + 0.005, rest_z=hh, upright=True,
        params={"radius": r, "half_height": hh, "mass": obj.mass, "friction": obj.friction},
    )


def cube_clutter(rng) -> TaskInstance:
    """Small cube among distractors -> tripod from the top, yaw aligned to the cube."""
    h = rng.uniform(0.015, 0.022)
    yaw = rng.uniform(0, np.pi / 2)
    color = _color(rng)
    p = _xy(rng)
    pad = _place_far(rng, [p], 0.16)
    objs = [ObjectSpec("cube", "box", (h, h, h), (p[0], p[1], h), _yaw_quat(yaw), mass=rng.uniform(0.03, 0.1),
                       friction=rng.uniform(0.7, 1.2), rgba=COLORS[color])]
    descriptions = {"cube": f"{color} cube", "pad": "green pad"}
    taken = [p, pad]
    used = {color}
    for i in range(int(rng.integers(2, 4))):
        try:
            q = _place_far(rng, taken, 0.10)
        except RuntimeError:
            break  # no room left for another distractor
        taken.append(q)
        c = _color(rng, exclude=used)
        used.add(c)
        if rng.random() < 0.5:
            s = rng.uniform(0.015, 0.025)
            spec = ObjectSpec(f"distractor{i}", "box", (s, s, s), (q[0], q[1], s), _yaw_quat(rng.uniform(0, 1.6)),
                              mass=0.05, rgba=COLORS[c])
            descriptions[spec.name] = f"{c} block"
        else:
            rr, hh = rng.uniform(0.015, 0.025), rng.uniform(0.02, 0.04)
            spec = ObjectSpec(f"distractor{i}", "cylinder", (rr, hh), (q[0], q[1], hh), mass=0.05, rgba=COLORS[c])
            descriptions[spec.name] = f"{c} can"
        objs.append(spec)
    yaw_deg = float(np.degrees(yaw))
    yaw_deg = (yaw_deg + 45.0) % 90.0 - 45.0  # cube symmetry: align to the nearest face pair
    return TaskInstance(
        task="cube_clutter", instruction=f"put the {color} cube on the green pad",
        spec=_scene(rng, objs + [_pad(pad)]), target="cube", target_desc=f"{color} cube",
        descriptions=descriptions, pad_pos=pad,
        mode="tripod", force="medium", approach="top", yaw=round(yaw_deg, 1),
        grasp_z=h, place_z=h + 0.005, rest_z=h, upright=False,
        params={"half": h, "yaw_deg": yaw_deg, "mass": objs[0].mass, "n_distractors": len(objs) - 1},
    )


TASKS = {"bottle_place": bottle_place, "peg_place": peg_place, "cube_clutter": cube_clutter}


def _goal_report(sim, inst: TaskInstance, goal: dict) -> dict[str, bool]:
    """Zero-shot goals (zeroshot_tasks): every target placed, resting, upright where needed, released."""
    m, d = sim.m, sim.d
    on, rest, up = [], [], []
    for t in goal["targets"]:
        b = m.body(t).id
        pos = d.xpos[b]
        rz = goal["rest_z"][t]
        if goal["kind"] == "pad":
            on.append(np.linalg.norm(pos[:2] - inst.pad_pos) < PAD_RADIUS)
            z_ref = rz
        elif goal["kind"] == "on_object":
            sb = m.body(goal["support"]).id
            sp, sh = d.xpos[sb], goal["support_half"]
            on.append(np.linalg.norm(pos[:2] - sp[:2]) < sh)
            z_ref = sp[2] + sh + rz
        else:  # near_object: standing on the table beside the reference, not touching it far away
            sp = d.xpos[m.body(goal["support"]).id]
            gap = np.linalg.norm(pos[:2] - sp[:2]) - goal["radius"][t] - goal["radius"][goal["support"]]
            on.append(-0.005 < gap < goal["max_gap"])
            z_ref = rz
        rest.append(abs(pos[2] - z_ref) < 0.012 and np.linalg.norm(d.cvel[b][3:]) < 0.05)
        up.append(not goal["upright"].get(t) or d.xmat[b].reshape(3, 3)[2, 2] > np.cos(np.radians(20)))
    return {"on_pad": bool(all(on)), "resting": bool(all(rest)),
            "released": not any(sim.finger_contacts(targets_only=True).values()), "upright": bool(all(up))}


def success_report(sim, inst: TaskInstance) -> dict[str, bool]:
    """Each success condition separately, for debugging failed episodes."""
    goal = inst.params.get("goal")
    if goal:
        return _goal_report(sim, inst, goal)
    m, d = sim.m, sim.d
    b = m.body(inst.target).id
    pos = d.xpos[b]
    rep = {
        "on_pad": bool(np.linalg.norm(pos[:2] - inst.pad_pos) < PAD_RADIUS),
        # linear speed only (cvel = [angular, linear]): thin pegs keep rocking slightly in MuJoCo 3.x
        "resting": bool(abs(pos[2] - inst.rest_z) < 0.01 and np.linalg.norm(d.cvel[b][3:]) < 0.05),
        "released": not any(sim.finger_contacts(targets_only=True).values()),
        "upright": True,
    }
    if inst.upright:
        rep["upright"] = bool(d.xmat[b].reshape(3, 3)[2, 2] > np.cos(np.radians(20)))
    return rep


def success(sim, inst: TaskInstance) -> bool:
    """Object resting on the pad, released, and (if required) upright."""
    return all(success_report(sim, inst).values())
