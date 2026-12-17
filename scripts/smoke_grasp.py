"""Smoke test: top-down grasp + lift for each grasp mode, renders frames to outputs/smoke/.

Usage: .venv/Scripts/python scripts/smoke_grasp.py [mode ...]
"""
import sys
from pathlib import Path

import imageio.v3 as iio
import mujoco
import numpy as np

from lento_dex.sim.hand_sim import HandSim
from lento_dex.sim.scene import ObjectSpec, SceneSpec, load

OUT = Path("outputs/smoke")
OUT.mkdir(parents=True, exist_ok=True)

# cylinder lying along y (axis perpendicular to the fingers) -> rotate z-axis onto y
LYING_Y = (0.707107, 0.707107, 0.0, 0.0)

# Side grasp: palm faces world +x, thumb up (hand y = world z), fingers toward world -y.
# Columns of R are the hand axes in world: x_h=(0,-1,0), y_h=(0,0,1), z_h=(-1,0,0).
SIDE_R = np.array([[0, 0, -1], [-1, 0, 0], [0, 1, 0]], float)
SIDE_Q = np.zeros(4); mujoco.mju_mat2Quat(SIDE_Q, SIDE_R.flatten())
DOWN_Q = np.array([1.0, 0, 0, 0])

# mode: (object, force, wrist quat, approach direction in world)
CASES = {
    "power": (ObjectSpec("obj", "cylinder", (0.03, 0.08), (0.0, 0.0, 0.08), mass=0.4,
                         rgba=(0.2, 0.5, 0.8, 1)), "firm"),
    "pinch": (ObjectSpec("obj", "cylinder", (0.008, 0.025), (0.0, 0.0, 0.025), mass=0.03,
                         rgba=(0.9, 0.6, 0.1, 1)), "medium"),
    "tripod": (ObjectSpec("obj", "box", (0.018, 0.018, 0.018), (0.0, 0.0, 0.018), mass=0.06,
                          rgba=(0.3, 0.7, 0.3, 1)), "medium"),
    "lateral": (ObjectSpec("obj", "box", (0.035, 0.025, 0.003), (0.0, 0.0, 0.003), mass=0.02,
                           rgba=(0.8, 0.2, 0.6, 1)), "medium"),
}


def snap(r, d, cam, name):
    r.update_scene(d, camera=cam)
    iio.imwrite(OUT / f"{name}_{cam}.png", r.render())


APPROACH = {"power": (SIDE_Q, np.array([1.0, 0, 0]))}


def run(mode: str) -> dict:
    obj, force = CASES[mode]
    quat, approach = APPROACH.get(mode, (DOWN_Q, np.array([0, 0, -1.0])))
    R = np.zeros(9); mujoco.mju_quat2Mat(R, quat); R = R.reshape(3, 3)
    m, d = load(SceneSpec(objects=[obj]))
    sim = HandSim(m, d, target_objects=["obj"])
    tcp = R @ sim.tcp_offsets()[mode]  # TCP offset in world
    obj_c = np.array(obj.pos)
    r = mujoco.Renderer(m, 480, 640)

    def wrist_for_tcp(p):
        return p - tcp

    # start: open pre-shape well above the object
    mujoco.mj_forward(m, d)
    d.mocap_pos[sim.mocap_id] = wrist_for_tcp(obj_c - 0.12 * approach)
    d.mocap_quat[sim.mocap_id] = quat
    d.qpos[:7] = np.concatenate([d.mocap_pos[sim.mocap_id], quat])
    sim.grasp(mode, 1.0, force, hold=0.1)
    sim.move_wrist(wrist_for_tcp(obj_c - 0.06 * approach))
    sim.move_wrist(wrist_for_tcp(obj_c), speed=0.1)
    snap(r, d, "side", f"{mode}_1pre")
    g = sim.grasp(mode, 0.0, force)
    snap(r, d, "side", f"{mode}_2closed")
    z0 = d.xpos[m.body("obj").id][2]
    reached, slipped = sim.move_wrist(sim.wrist_pose()[0] + [0, 0, 0.10], speed=0.15)
    sim.step(int(1.0 / sim.dt))  # hold 1 s
    z1 = d.xpos[m.body("obj").id][2]
    snap(r, d, "side", f"{mode}_3lifted")
    snap(r, d, "overhead", f"{mode}_3lifted")
    after = sim.result()
    return {
        "mode": mode,
        "tcp": tcp.round(3).tolist(),
        "grasp_contacts": g.contacts,
        "force_limit": g.force_limit,
        "settled": g.settled,
        "lift_dz": round(float(z1 - z0), 3),
        "lifted": bool(z1 - z0 > 0.07),
        "contacts_after": after.contacts,
        "slip_during_lift": slipped,
    }


if __name__ == "__main__":
    modes = sys.argv[1:] or list(CASES)
    for mode in modes:
        print(run(mode))
