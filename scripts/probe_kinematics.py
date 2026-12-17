"""Print fingertip positions in the wrist frame (x=finger dir, -z=palm normal, +y=thumb side)."""
import itertools
import numpy as np, mujoco
from lento_dex.sim.scene import SceneSpec, load
from lento_dex.hand.synergy import posture, ALLEGRO_FINGER_ORDER

m, d = load(SceneSpec())
tips = {"index": "ff_tip", "middle": "mf_tip", "ring": "rf_tip", "thumb": "th_tip"}
jn = [f"{p}j{k}" for p in ("ff", "mf", "rf", "th") for k in range(4)]
adr = [m.jnt_qposadr[m.joint(n).id] for n in jn]
w = m.body("wrist").id

def tip_positions(q):
    d.qpos[:] = m.qpos0
    d.qpos[adr] = q
    mujoco.mj_kinematics(m, d)
    R, p = d.xmat[w].reshape(3, 3), d.xpos[w]
    return {f: R.T @ (d.xpos[m.body(b).id] - p) for f, b in tips.items()}

print("open hand (all zeros, thumb at lower limits):")
q0 = np.zeros(16); q0[12] = 0.263
for f, v in tip_positions(q0).items(): print(f"  {f:6s}", v.round(3))
print("index flex sweep (mcp=pip=dip=s):")
for s in (0.0, 0.4, 0.8, 1.2, 1.6):
    q = q0.copy(); q[1:4] = s
    print(f"  s={s:.1f}", tip_positions(q)["index"].round(3))
print("thumb sweep thj0 (rotation) x thj1 (abduction), thj2=thj3=0.3:")
for a, b in itertools.product((0.3, 0.8, 1.396), (0.0, 0.5, 1.1)):
    q = q0.copy(); q[12:16] = [a, b, 0.3, 0.3]
    print(f"  thj0={a:.2f} thj1={b:.2f}", tip_positions(q)["thumb"].round(3))
print("thumb flex sweep at thj0=1.3 thj1=0.6:")
for s in (0.0, 0.5, 1.0, 1.5):
    q = q0.copy(); q[12:16] = [1.3, 0.6, s, s]
    print(f"  s={s:.1f}", tip_positions(q)["thumb"].round(3))
