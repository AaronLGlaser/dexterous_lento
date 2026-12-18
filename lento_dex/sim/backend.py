"""SimBackend: serves the I*_dex primitives from the MuJoCo simulation.

Pose convention (PROVISIONAL, until aligned with Lento 1.0's move_pose):
    move_pose(pos, approach="top", yaw=0.0)
        pos       [x, y, z] in metres, world frame (table top is z = 0); the
                  active grasp mode's TCP is placed there, not the wrist.
        approach  "top"  palm down, fingers pointing along yaw
                  "side" palm vertical, facing the approach direction yaw,
                         thumb up (power grasps on upright objects)
        yaw       degrees about world z
    move_delta(dx, dy, dz)   Cartesian wrist translation in metres, keeps orientation
    ground(query)            [x, y, z] centre of the best-matching object (privileged
                             stand-in for MolmoPoint grounding)
Every conversion from these arguments to a wrist pose goes through
`_pose_from_args`, so aligning with Lento's convention is a one-place change.
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from lento_dex.ari.spec import ARIError, Receipt
from lento_dex.hand.synergy import TCP
from lento_dex.sim.hand_sim import HandSim

SLIP_DRIFT = 0.015  # m of held-object motion in the hand frame that counts as slip
LOSS_DEBOUNCE = 0.03  # s without any finger contact on a held object before interrupting
GRASP_TIMEOUT = 1.5
GRASP_SETTLE = 0.15
GRASP_HOLD = 0.2
REORIENT_ANGLE = 0.35  # rad; bigger orientation changes rotate at SAFE_Z first
SAFE_Z = 0.22  # wrist height for re-orienting
WORKSPACE_LO = np.array([-0.35, -0.35, 0.0])
WORKSPACE_HI = np.array([0.35, 0.35, 0.40])


def wrist_rotation(approach: str, yaw_deg: float) -> np.ndarray:
    """Wrist rotation matrix (columns = hand axes in world)."""
    c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
    if approach == "top":
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    if approach == "side":
        a = np.array([c, s, 0.0])  # approach direction = palm normal
        z_h, y_h = -a, np.array([0.0, 0.0, 1.0])
        x_h = np.cross(y_h, z_h)
        return np.stack([x_h, y_h, z_h], axis=1)
    raise ARIError(f'approach must be "top" or "side", got {approach!r}')


def mat2quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).flatten())
    return q


class _Monitor:
    """Slip / object-loss detector for held objects, polled every control tick.

    Slip = a held object has drifted more than SLIP_DRIFT in the hand frame
    since monitoring started. In sim this is a sturdier stand-in for fingertip
    shear: brief lags inside a compliant grasp (e.g. at lift-off) stay below
    the threshold, while real sliding crosses it within a few centimetres of
    motion. Loss = no finger touches any held object for LOSS_DEBOUNCE.
    """

    def __init__(self, sim: HandSim, holding: bool):
        self.sim, self.holding = sim, holding
        self.loss_t = 0.0
        self.slipped = self.lost = False
        self.held = sim.touched_bodies() if holding else []
        self.ref = {b: self._in_hand(b) for b in self.held}

    def _in_hand(self, body: int) -> np.ndarray:
        d, w = self.sim.d, self.sim.wrist_body
        return d.xmat[w].reshape(3, 3).T @ (d.xpos[body] - d.xpos[w])

    def poll(self) -> bool:
        if self.held:
            drift = max(np.linalg.norm(self._in_hand(b) - self.ref[b]) for b in self.held)
            self.slipped |= drift > SLIP_DRIFT
            touching = any(self.sim.finger_contacts(targets_only=True).values())
            self.loss_t = 0.0 if touching else self.loss_t + self.sim.dt
            self.lost |= self.loss_t >= LOSS_DEBOUNCE
        return self.slipped or self.lost


class SimBackend:
    def __init__(self, sim: HandSim, descriptions: dict[str, str]):
        """descriptions: object body name -> natural-language description ("blue bottle")."""
        self.sim = sim
        self.descriptions = descriptions
        self.approach, self.yaw = "top", 0.0
        self.force = "medium"

    # ----------------------------------------------------------- helpers
    def _receipt(self, status: str = "ok", slip: bool = False, message: str | None = None) -> Receipt:
        r = self.sim.result(settled=True, slip=slip)
        return Receipt(status=status, grasp_mode=self.sim.ctrl.mode, contacts=r.contacts,
                       force_limit=r.force_limit, slip=slip, message=message)

    def holding(self) -> bool:
        return any(self.sim.finger_contacts(targets_only=True).values())

    def _pose_from_args(self, pos: Any, approach: str, yaw: float) -> tuple[np.ndarray, np.ndarray]:
        try:
            p = np.asarray(pos, float).reshape(3)
        except Exception:
            raise ARIError(f"pos must be [x, y, z] in metres, got {pos!r}")
        if not np.all(np.isfinite(p)):
            raise ARIError("pos must be finite")
        p = np.clip(p, WORKSPACE_LO, WORKSPACE_HI)
        R = wrist_rotation(approach, float(yaw))
        wrist = p - R @ np.asarray(TCP[self.sim.ctrl.mode])
        return wrist, mat2quat(R)

    def _move(self, wrist_pos: np.ndarray, quat: np.ndarray | None, speed: float = 0.25) -> Receipt:
        mon = _Monitor(self.sim, self.holding())
        reached, _ = self.sim.move_wrist(wrist_pos, quat, speed=speed, watch_slip=False, interrupt=mon.poll)
        if mon.slipped or mon.lost:
            self.sim.step(int(0.1 / self.sim.dt))  # let the scene settle after the interrupt
            msg = "slip detected, motion stopped" if mon.slipped else "object lost, motion stopped"
            return self._receipt("interrupted", slip=mon.slipped, message=msg)
        if not reached:
            return self._receipt("error", message="pose not reached (blocked or out of reach)")
        return self._receipt()

    # -------------------------------------------------------- primitives
    def ground(self, query: str) -> list[float]:
        if not isinstance(query, str) or not query.strip():
            raise ARIError("ground(query) needs a non-empty description string")
        q = set(query.lower().replace("the ", "").split())
        best, score = None, 0
        for name, desc in self.descriptions.items():
            s = len(q & set(desc.lower().split()))
            if s > score:
                best, score = name, s
        if best is None:
            raise ARIError(f"nothing matching {query!r} found")
        p = self.sim.d.xpos[self.sim.m.body(best).id]
        return [round(float(v), 3) for v in p]

    def move_pose(self, pos: Any, approach: str = "top", yaw: float = 0.0) -> Receipt:
        wrist, quat = self._pose_from_args(pos, approach, yaw)
        self.approach, self.yaw = approach, float(yaw)
        sim = self.sim
        q_now = sim.d.mocap_quat[sim.mocap_id].copy()
        dq = np.zeros(3)
        mujoco.mju_subQuat(dq, quat, q_now)
        if np.linalg.norm(dq) > REORIENT_ANGLE:
            # Large re-orientation: rise to a safe height and rotate there first, so
            # sweeping fingers never pass through objects (what a planner would do).
            p_now = sim.d.mocap_pos[sim.mocap_id].copy()
            safe = np.array([p_now[0], p_now[1], max(p_now[2], SAFE_Z)])
            r = self._move(safe, q_now)
            if r.status == "ok":
                r = self._move(safe, quat)
            if r.status != "ok":
                return r
        return self._move(wrist, quat)

    def move_delta(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> Receipt:
        try:
            d = np.array([dx, dy, dz], float)
        except Exception:
            raise ARIError("move_delta takes dx, dy, dz in metres")
        if np.linalg.norm(d) > 0.3:
            raise ARIError("move_delta step too large (max 0.3 m)")
        target = self.sim.d.mocap_pos[self.sim.mocap_id] + d
        return self._move(target, None, speed=0.2)

    def set_grasp(self, mode: str, aperture: float, force: str) -> Receipt:
        sim = self.sim  # a mode switch never moves the arm; the new TCP applies from the next move_pose
        sim.set_force(force)
        sim.ctrl.command(mode, aperture, force)
        self.force = force
        t0 = sim.d.time
        while not sim.ctrl.settled() and sim.d.time - t0 < GRASP_TIMEOUT:
            sim.step()
        sim.step(int(GRASP_SETTLE / sim.dt))  # squeeze builds up; object may shift into place
        mon = _Monitor(sim, holding=aperture < 0.5 and self.holding())
        t1 = sim.d.time
        while sim.d.time - t1 < GRASP_HOLD:
            sim.step()
            mon.poll()
        return self._receipt(slip=mon.slipped)

    def finish(self) -> Receipt:
        return self._receipt()
