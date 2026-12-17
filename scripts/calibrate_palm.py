"""Find the palm->wrist rotation so that fingers point +x and the palm faces -z.

Loads the hand with an identity palm quat, measures (in the wrist frame) the
finger direction and the direction the fingertips move when they flex, then
prints the quaternion to paste into scene.PALM_QUAT_IN_WRIST.
"""
import numpy as np
import mujoco

from lento_dex.sim import scene

scene.PALM_QUAT_IN_WRIST = "1 0 0 0"
m, d = scene.load(scene.SceneSpec())
tips = ["ff_tip", "mf_tip", "rf_tip"]
jid = {m.joint(i).name: i for i in range(m.njnt)}

def tip_pos(flex):
    d.qpos[:] = m.qpos0
    for f in ("ff", "mf", "rf"):
        for k, v in zip((1, 2, 3), flex):
            d.qpos[m.jnt_qposadr[jid[f"{f}j{k}"]]] = v
    mujoco.mj_kinematics(m, d)
    w = m.body("wrist").id
    R, p = d.xmat[w].reshape(3, 3), d.xpos[w]
    tp = np.mean([R.T @ (d.xpos[m.body(t).id] - p) for t in tips], axis=0)
    th = R.T @ (d.xpos[m.body("th_base").id] - p)
    return tp, th

open_tp, th = tip_pos((0, 0, 0))
closed_tp, _ = tip_pos((1.2, 1.2, 1.2))
x = open_tp / np.linalg.norm(open_tp)
flex = closed_tp - open_tp
z = -(flex - flex @ x * x); z /= np.linalg.norm(z)
y = np.cross(z, x)
print("finger dir (palm-identity frame):", x.round(3), " palm normal:", (-z).round(3), " thumb base:", th.round(3))
print("thumb on +y side after rotation:", float(y @ th) > 0)
Rm = np.stack([x, y, z])  # rows: new axes expressed in old frame -> maps old->new
q = np.zeros(4); mujoco.mju_mat2Quat(q, Rm.flatten())
print("PALM_QUAT_IN_WRIST =", " ".join(f"{v:.6g}" for v in q))
