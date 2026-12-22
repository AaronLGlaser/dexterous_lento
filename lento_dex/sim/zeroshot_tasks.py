"""Zero-shot tasks: never in the teacher, DAgger or LIBERO training data.

Level 1, new objects, same goal ("put X on the green pad"):
    ball_place    sphere: no grasp was ever demonstrated on a ball
    can_place     short wide can: between the bottle (side power) and the cube (top tripod)
    plate_place   flat plate lying on the table: thin, needs a careful low grasp
Level 2, new goals with known objects:
    cube_stack    "put the red cube on top of the blue block": the target is an object, not the pad
    bottle_next   "put the red bottle next to the blue can": a reference object, no pad
Level 3, composition:
    cube_then_peg "put the red cube on the green pad, then the blue peg": two objects, two grasp modes

Every instance carries params["goal"], which tasks.success_report() evaluates:
    {"kind": "pad" | "on_object" | "near_object", "targets": [...], "support": name,
     "rest_z": {target: centre height}, "upright": {target: bool}}
The grasp fields of TaskInstance (mode, approach, ...) are only a guess for the first target;
no teacher is run on these tasks.
"""

from __future__ import annotations

import numpy as np

from lento_dex.sim.scene import ObjectSpec
from lento_dex.sim.tasks import COLORS, TaskInstance, _color, _pad, _place_far, _scene, _xy, _yaw_quat


def _two_colors(rng) -> tuple[str, str]:
    a = _color(rng)
    return a, _color(rng, exclude=(a, "white"))


# ---------------------------------------------------------------- level 1
def ball_place(rng) -> TaskInstance:
    r = rng.uniform(0.02, 0.028)
    color = _color(rng)
    p = _xy(rng)
    pad = _place_far(rng, [p], 0.16)
    obj = ObjectSpec("ball", "sphere", (r,), (p[0], p[1], r), mass=rng.uniform(0.03, 0.1),
                     friction=rng.uniform(0.8, 1.2), rgba=COLORS[color])
    goal = {"kind": "pad", "targets": ["ball"], "rest_z": {"ball": r}, "upright": {"ball": False}}
    return TaskInstance(
        task="ball_place", instruction=f"put the {color} ball on the green pad",
        spec=_scene(rng, [obj, _pad(pad)]), target="ball", target_desc=f"{color} ball",
        descriptions={"ball": f"{color} ball", "pad": "green pad"}, pad_pos=pad,
        mode="tripod", force="medium", approach="top", yaw=0.0, grasp_z=r, place_z=r + 0.005, rest_z=r,
        upright=False, params={"radius": r, "goal": goal},
    )


def can_place(rng) -> TaskInstance:
    r, hh = rng.uniform(0.033, 0.042), rng.uniform(0.025, 0.035)
    color = _color(rng)
    p = _xy(rng, lo=(-0.02, -0.12), hi=(0.10, 0.12))
    pad = _place_far(rng, [p], 0.18)
    obj = ObjectSpec("can", "cylinder", (r, hh), (p[0], p[1], hh), mass=rng.uniform(0.1, 0.3),
                     friction=rng.uniform(0.8, 1.2), rgba=COLORS[color])
    goal = {"kind": "pad", "targets": ["can"], "rest_z": {"can": hh}, "upright": {"can": True}}
    return TaskInstance(
        task="can_place", instruction=f"put the {color} can on the green pad",
        spec=_scene(rng, [obj, _pad(pad)]), target="can", target_desc=f"{color} can",
        descriptions={"can": f"{color} can", "pad": "green pad"}, pad_pos=pad,
        mode="power", force="firm", approach="top", yaw=0.0, grasp_z=hh, place_z=hh + 0.01, rest_z=hh,
        upright=True, params={"radius": r, "half_height": hh, "goal": goal},
    )


def plate_place(rng) -> TaskInstance:
    hx, hy, hz = rng.uniform(0.03, 0.04), rng.uniform(0.022, 0.028), rng.uniform(0.006, 0.009)
    yaw = rng.uniform(0, np.pi)
    color = _color(rng)
    p = _xy(rng)
    pad = _place_far(rng, [p], 0.17)
    obj = ObjectSpec("plate", "box", (hx, hy, hz), (p[0], p[1], hz), _yaw_quat(yaw), mass=rng.uniform(0.03, 0.08),
                     friction=rng.uniform(0.8, 1.2), rgba=COLORS[color])
    goal = {"kind": "pad", "targets": ["plate"], "rest_z": {"plate": hz}, "upright": {"plate": True}}
    return TaskInstance(
        task="plate_place", instruction=f"put the flat {color} plate on the green pad",
        spec=_scene(rng, [obj, _pad(pad)]), target="plate", target_desc=f"flat {color} plate",
        descriptions={"plate": f"flat {color} plate", "pad": "green pad"}, pad_pos=pad,
        mode="pinch", force="medium", approach="top", yaw=float(np.degrees(yaw)), grasp_z=hz, place_z=hz + 0.005,
        rest_z=hz, upright=True, params={"half": (hx, hy, hz), "goal": goal},
    )


# ---------------------------------------------------------------- level 2
def cube_stack(rng) -> TaskInstance:
    h = rng.uniform(0.016, 0.02)
    s = rng.uniform(0.026, 0.032)  # support block half size: wider than the cube
    ca, cb = _two_colors(rng)
    p = _xy(rng)
    q = _place_far(rng, [p], 0.15)
    cube = ObjectSpec("cube", "box", (h, h, h), (p[0], p[1], h), _yaw_quat(rng.uniform(0, 1.5)),
                      mass=rng.uniform(0.03, 0.08), friction=rng.uniform(0.8, 1.2), rgba=COLORS[ca])
    block = ObjectSpec("block", "box", (s, s, s), (q[0], q[1], s), _yaw_quat(rng.uniform(0, 1.5)),
                       mass=0.5, friction=1.0, rgba=COLORS[cb])
    goal = {"kind": "on_object", "targets": ["cube"], "support": "block", "support_half": s,
            "rest_z": {"cube": h}, "upright": {"cube": False}}
    return TaskInstance(
        task="cube_stack", instruction=f"put the {ca} cube on top of the {cb} block",
        spec=_scene(rng, [cube, block]), target="cube", target_desc=f"{ca} cube",
        descriptions={"cube": f"{ca} cube", "block": f"{cb} block"}, pad_pos=q,
        mode="tripod", force="medium", approach="top", yaw=0.0, grasp_z=h, place_z=2 * s + h + 0.005, rest_z=h,
        upright=False, params={"goal": goal},
    )


def bottle_next(rng) -> TaskInstance:
    r, hh = rng.uniform(0.026, 0.032), rng.uniform(0.07, 0.085)
    rc, hc = rng.uniform(0.02, 0.026), rng.uniform(0.025, 0.035)
    ca, cb = _two_colors(rng)
    p = _xy(rng, lo=(-0.02, -0.12), hi=(0.10, 0.12))
    q = _place_far(rng, [p], 0.18)
    bottle = ObjectSpec("bottle", "cylinder", (r, hh), (p[0], p[1], hh), mass=rng.uniform(0.2, 0.5),
                        friction=rng.uniform(0.8, 1.2), rgba=COLORS[ca])
    can = ObjectSpec("can", "cylinder", (rc, hc), (q[0], q[1], hc), mass=0.4, friction=1.0, rgba=COLORS[cb])
    goal = {"kind": "near_object", "targets": ["bottle"], "support": "can", "radius": {"bottle": r, "can": rc},
            "max_gap": 0.06, "rest_z": {"bottle": hh}, "upright": {"bottle": True}}
    return TaskInstance(
        task="bottle_next", instruction=f"put the {ca} bottle next to the {cb} can",
        spec=_scene(rng, [bottle, can]), target="bottle", target_desc=f"{ca} bottle",
        descriptions={"bottle": f"{ca} bottle", "can": f"{cb} can"}, pad_pos=q,
        mode="power", force="firm", approach="side", yaw=0.0, grasp_z=max(hh, 0.07), place_z=max(hh, 0.07) + 0.01,
        rest_z=hh, upright=True, params={"goal": goal},
    )


# ---------------------------------------------------------------- level 3
def cube_then_peg(rng) -> TaskInstance:
    h = rng.uniform(0.015, 0.019)
    pr, ph = rng.uniform(0.007, 0.01), rng.uniform(0.02, 0.028)
    ca, cb = _two_colors(rng)
    p1 = _xy(rng)
    p2 = _place_far(rng, [p1], 0.10)
    pad = _place_far(rng, [p1, p2], 0.16)
    cube = ObjectSpec("cube", "box", (h, h, h), (p1[0], p1[1], h), _yaw_quat(rng.uniform(0, 1.5)),
                      mass=rng.uniform(0.03, 0.08), friction=rng.uniform(0.8, 1.2), rgba=COLORS[ca])
    peg = ObjectSpec("peg", "cylinder", (pr, ph), (p2[0], p2[1], ph), mass=rng.uniform(0.01, 0.04),
                     friction=rng.uniform(0.8, 1.2), rgba=COLORS[cb])
    goal = {"kind": "pad", "targets": ["cube", "peg"], "rest_z": {"cube": h, "peg": ph},
            "upright": {"cube": False, "peg": True}}
    return TaskInstance(
        task="cube_then_peg", instruction=f"put the {ca} cube on the green pad, then put the {cb} peg on the green pad",
        spec=_scene(rng, [cube, peg, _pad(pad)]), target="cube", target_desc=f"{ca} cube",
        descriptions={"cube": f"{ca} cube", "peg": f"{cb} peg", "pad": "green pad"}, pad_pos=pad,
        mode="tripod", force="medium", approach="top", yaw=0.0, grasp_z=h, place_z=h + 0.005, rest_z=h,
        upright=False, params={"goal": goal},
    )


ZEROSHOT_TASKS = {
    "ball_place": ball_place, "can_place": can_place, "plate_place": plate_place,
    "cube_stack": cube_stack, "bottle_next": bottle_next, "cube_then_peg": cube_then_peg,
}
ZEROSHOT_ORDER = tuple(ZEROSHOT_TASKS)
