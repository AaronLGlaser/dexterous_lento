"""Design closed/open synergy postures by per-finger IK on fingertip-pad targets.

Targets are given in the wrist frame relative to each mode's grasp centre G
(which is also the mode's TCP). Prints a POSTURES dict to paste into
lento_dex/hand/synergy.py, plus the residual error for each target.
"""
import numpy as np, mujoco
from lento_dex.sim.scene import SceneSpec, load

m, d = load(SceneSpec())
w = m.body("wrist").id
PFX = {"index": "ff", "middle": "mf", "ring": "rf", "thumb": "th"}
pad_geom = {}
for f, p in PFX.items():
    b = m.body(f"{p}_tip").id
    pad_geom[f] = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and m.geom_group[g] == 3][0]
dof = {f: [m.jnt_dofadr[m.joint(f"{p}j{k}").id] for k in range(4)] for f, p in PFX.items()}
qadr = {f: [m.jnt_qposadr[m.joint(f"{p}j{k}").id] for k in range(4)] for f, p in PFX.items()}
lim = {f: m.jnt_range[[m.joint(f"{p}j{k}").id for k in range(4)]] for f, p in PFX.items()}

def pad_pos(f):
    R, p = d.xmat[w].reshape(3, 3), d.xpos[w]
    return R.T @ (d.geom_xpos[pad_geom[f]] - p), R

def ik(f, target, q_nom, lam=1e-4, iters=300):
    q = np.clip(np.array(q_nom, float), lim[f][:, 0], lim[f][:, 1])
    jacp = np.zeros((3, m.nv))
    for _ in range(iters):
        d.qpos[:] = m.qpos0; d.qpos[qadr[f]] = q
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        x, R = pad_pos(f)
        mujoco.mj_jac(m, d, jacp, None, d.geom_xpos[pad_geom[f]], m.geom_bodyid[pad_geom[f]])
        J = R.T @ jacp[:, dof[f]]
        e = np.asarray(target) - x
        H = J.T @ J + lam * np.eye(4)
        dq = np.linalg.solve(H, J.T @ e + lam * 0.05 * (np.asarray(q_nom) - q))
        q = np.clip(q + 0.7 * dq, lim[f][:, 0], lim[f][:, 1])
    d.qpos[:] = m.qpos0; d.qpos[qadr[f]] = q; mujoco.mj_kinematics(m, d)
    return q, float(np.linalg.norm(np.asarray(target) - pad_pos(f)[0]))

FN = [0.0, 0.9, 0.9, 0.6]        # finger nominal
TN = [1.2, 0.5, 0.6, 0.6]        # thumb nominal
TUCK = [0.0, 1.45, 1.55, 1.40]

# mode: G (TCP), {finger: (closed pad offset from G, open pad offset from G)}
DESIGN = {
    "pinch": ((-0.010, 0.040, -0.072), {
        "index": ((-0.012, 0.0, 0.0), (0.040, 0.0, 0.025)),
        "thumb": ((0.012, 0.0, 0.0), (-0.035, 0.0, -0.005)),
    }),
    # power: side grasp of an upright cylinder (r ~ 3 cm) whose axis runs along the
    # hand's y. Nothing is below the object, so the finger pads wrap past its
    # far side (form closure); the thumb closes from the -x side.
    "power": ((0.005, 0.000, -0.045), {
        "index": ((-0.005, 0.045, -0.030), (0.085, 0.050, -0.010)),
        "middle": ((-0.005, 0.000, -0.030), (0.085, 0.000, -0.010)),
        "ring": ((-0.005, -0.045, -0.030), (0.085, -0.050, -0.010)),
        "thumb": ((-0.015, 0.020, -0.020), (-0.060, 0.080, 0.000)),
    }),
    "tripod": ((-0.010, 0.020, -0.072), {
        "index": ((-0.012, 0.016, 0.0), (0.040, 0.016, 0.025)),
        "middle": ((-0.012, -0.016, 0.0), (0.040, -0.016, 0.025)),
        "thumb": ((0.014, 0.0, 0.0), (-0.035, 0.0, -0.005)),
    }),
}

out = {}
for mode, (G, fingers) in DESIGN.items():
    G = np.array(G); out[mode] = {}
    for f in ("index", "middle", "ring", "thumb"):
        if f not in fingers:
            out[mode][f] = (TUCK, TUCK); continue
        c_off, o_off = fingers[f]
        nom = TN if f == "thumb" else FN
        qc, ec = ik(f, G + c_off, nom)
        qo, eo = ik(f, G + o_off, nom)
        out[mode][f] = (qc.round(3).tolist(), qo.round(3).tolist())
        print(f"{mode:7s} {f:6s} err closed {ec*1000:5.1f} mm  open {eo*1000:5.1f} mm")
print("POSTURES_IK =", out)
