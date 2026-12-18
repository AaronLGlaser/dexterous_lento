"""Low-level simulation wrapper: synergy control loop, wrist motion, tactile sensing.

This is the 500 Hz layer below the ARI. The ARI backend (next step) calls
grasp() and move_wrist() and turns their results into receipts.
"""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from lento_dex.ari.spec import FINGERS
from lento_dex.hand.synergy import ALLEGRO_FINGER_ORDER, FORCE_TORQUE, SynergyController

FINGER_PREFIX = {"ff_": "index", "mf_": "middle", "rf_": "ring", "th_": "thumb"}
JOINT_PREFIX = {"index": "ff", "middle": "mf", "ring": "rf", "thumb": "th"}

SLIP_SPEED = 0.03  # m/s tangential speed of object vs fingertip that counts as slip
FORCE_LIMIT_FRAC = 0.85  # actuator force above this fraction of the cap counts as "at limit"


@dataclass
class GraspResult:
    contacts: list[str]
    force_limit: bool
    slip: bool
    settled: bool
    time: float


class HandSim:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, target_objects: list[str] | None = None):
        self.m, self.d = model, data
        self.dt = model.opt.timestep
        self.ctrl = SynergyController(kp=float(model.actuator_gainprm[0, 0]))

        # actuator index for each (finger, k) in Allegro order: names ffa0..tha3
        self.act_ids = np.array(
            [model.actuator(f"{JOINT_PREFIX[f]}a{k}").id for f in ALLEGRO_FINGER_ORDER for k in range(4)]
        )

        # geom -> finger, for every collision geom under each finger chain
        self.geom_finger: dict[int, str] = {}
        self.hand_geoms: set[int] = set()
        hand_root = model.body("palm").id
        for g in range(model.ngeom):
            b = model.geom_bodyid[g]
            if self._is_descendant(b, hand_root):
                self.hand_geoms.add(g)
                name = model.body(b).name
                for pre, finger in FINGER_PREFIX.items():
                    if name.startswith(pre):
                        self.geom_finger[g] = finger
        self.table_geom = model.geom("table").id
        # geoms on bodies without joints (table, fixtures) never trigger a finger halt
        self.static_geoms = {g for g in range(model.ngeom)
                             if g not in self.hand_geoms and model.body_dofnum[model.geom_bodyid[g]] == 0
                             and model.body_parentid[model.geom_bodyid[g]] == 0}
        self.tip_body = {f: model.body(f"{JOINT_PREFIX[f]}_tip").id for f in FINGERS}
        self.wrist_body = model.body("wrist").id
        self.mocap_id = model.body_mocapid[model.body("wrist_target").id]
        self.set_targets(target_objects or [])
        self.set_force("medium")
        self._write_ctrl(self.ctrl.step(0.0, {}))

    # ------------------------------------------------------------------ utils
    def _is_descendant(self, body: int, root: int) -> bool:
        while body != 0:
            if body == root:
                return True
            body = self.m.body_parentid[body]
        return False

    def set_targets(self, names: list[str]) -> None:
        """Objects whose contacts count in receipts (e.g. the object to pick)."""
        self.target_geoms = {self.m.geom(f"{n}_geom").id for n in names}

    def set_force(self, level: str) -> None:
        cap = FORCE_TORQUE[level] * 1.25
        self.m.actuator_forcerange[self.act_ids] = np.array([-cap, cap])
        self.m.actuator_forcelimited[self.act_ids] = 1
        self.force_cap = cap

    def _write_ctrl(self, q: np.ndarray) -> None:
        self.d.ctrl[self.act_ids] = q

    # --------------------------------------------------------------- sensing
    def finger_contacts(self, targets_only: bool = False) -> dict[str, bool]:
        """Per-finger contact with any object (or only target objects).

        The table and other static geoms never count: a finger pressing on the
        table just stalls at its torque cap, so it can keep sliding along the
        surface toward the object instead of halting there.
        """
        out = {f: False for f in FINGERS}
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                f = self.geom_finger.get(a)
                if f is None or b in self.hand_geoms or b in self.static_geoms:
                    continue
                if targets_only and b not in self.target_geoms:
                    continue
                out[f] = True
        return out

    def slip(self) -> bool:
        """Tangential sliding at any finger-object contact faster than SLIP_SPEED."""
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if not ((g1 in self.geom_finger and g2 in self.target_geoms) or
                    (g2 in self.geom_finger and g1 in self.target_geoms)):
                continue
            v = self.contact_velocity(i)  # [normal, tangent1, tangent2]
            if np.hypot(v[1], v[2]) > SLIP_SPEED:
                return True
        return False

    def touched_bodies(self) -> list[int]:
        """Bodies of target objects currently touched by any finger."""
        out = set()
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if a in self.geom_finger and b in self.target_geoms:
                    out.add(int(self.m.geom_bodyid[b]))
        return sorted(out)

    def max_slip_speed(self) -> float:
        """Speed of any finger-touched object relative to the hand (m/s).

        Measured at each finger contact point: object velocity minus the
        wrist's rigid-body velocity at that point. Unlike raw fingertip sliding
        speed, this ignores fingers legitimately sliding into place while they
        conform. It only fires when the object moves within the grasp.
        """
        best = 0.0
        res = np.zeros(6)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_BODY, self.wrist_body, res, 0)
        w_ang, w_lin = res[:3].copy(), res[3:].copy()
        w_pos = self.d.xpos[self.wrist_body]
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if g1 in self.geom_finger and g2 in self.target_geoms:
                g_obj = g2
            elif g2 in self.geom_finger and g1 in self.target_geoms:
                g_obj = g1
            else:
                continue
            mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_GEOM, g_obj, res, 0)
            v_obj = res[3:] + np.cross(res[:3], c.pos - self.d.geom_xpos[g_obj])
            v_hand = w_lin + np.cross(w_ang, c.pos - w_pos)
            best = max(best, float(np.linalg.norm(v_obj - v_hand)))
        return best

    def contact_velocity(self, i: int) -> np.ndarray:
        """Relative velocity (geom2 minus geom1) at contact point i, in the contact frame."""
        c = self.d.contact[i]
        res = np.zeros(6)
        v = []
        for g in (c.geom1, c.geom2):
            # [angular, linear] at the geom origin, world orientation
            mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_GEOM, g, res, 0)
            v.append(res[3:] + np.cross(res[:3], c.pos - self.d.geom_xpos[g]))
        return c.frame.reshape(3, 3) @ (v[1] - v[0])

    def at_force_limit(self) -> bool:
        f = np.abs(self.d.actuator_force[self.act_ids])
        return bool(np.any(f >= FORCE_LIMIT_FRAC * self.force_cap))

    # --------------------------------------------------------------- control
    def step(self, n: int = 1) -> None:
        for _ in range(n):
            contact = self.finger_contacts()
            self._write_ctrl(self.ctrl.step(self.dt, contact))
            mujoco.mj_step(self.m, self.d)

    def grasp(self, mode: str, aperture: float, force: str, timeout: float = 1.5, hold: float = 0.25) -> GraspResult:
        self.set_force(force)
        self.ctrl.command(mode, aperture, force)
        t0 = self.d.time
        while not self.ctrl.settled() and self.d.time - t0 < timeout:
            self.step()
        settled = self.ctrl.settled()
        slip = False
        t_hold = self.d.time
        while self.d.time - t_hold < hold:  # let the squeeze build up, watch for slip
            self.step()
            slip = slip or self.slip()
        return self.result(settled=settled, slip=slip, t=self.d.time - t0)

    def result(self, settled: bool = True, slip: bool | None = None, t: float = 0.0) -> GraspResult:
        c = self.finger_contacts(targets_only=True)
        return GraspResult(
            contacts=[f for f in FINGERS if c[f]],
            force_limit=self.at_force_limit(),
            slip=self.slip() if slip is None else slip,
            settled=settled,
            time=t,
        )

    def tcp_offsets(self) -> dict[str, np.ndarray]:
        """Dynamic TCP per grasp mode, in the wrist frame (see synergy.TCP)."""
        from lento_dex.hand.synergy import TCP

        return {k: np.array(v) for k, v in TCP.items()}

    def wrist_pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self.d.xpos[self.wrist_body].copy(), self.d.xquat[self.wrist_body].copy()

    def move_wrist(self, pos, quat=None, speed: float = 0.25, ang_speed: float = 1.5, settle: float = 0.15,
                   watch_slip: bool = True, interrupt=None) -> tuple[bool, bool]:
        """Drive the mocap target along a straight line (and slerp) to pos/quat.

        Returns (reached, slipped). `interrupt` is an optional callable checked
        every tick; returning True stops the motion (mid-motion Observer hook).
        """
        p0 = self.d.mocap_pos[self.mocap_id].copy()
        q0 = self.d.mocap_quat[self.mocap_id].copy()
        p1 = np.asarray(pos, float)
        q1 = q0 if quat is None else np.asarray(quat, float) / np.linalg.norm(quat)
        dq = np.zeros(3)
        mujoco.mju_subQuat(dq, q1, q0)
        T = max(np.linalg.norm(p1 - p0) / speed, np.linalg.norm(dq) / ang_speed, self.dt)
        slipped = False
        t, n = 0.0, int(np.ceil(T / self.dt))
        for k in range(1, n + 1):
            s = k / n
            s = 3 * s**2 - 2 * s**3  # smoothstep
            self.d.mocap_pos[self.mocap_id] = p0 + s * (p1 - p0)
            q = q0.copy()
            mujoco.mju_quatIntegrate(q, dq, s)
            self.d.mocap_quat[self.mocap_id] = q
            self.step()
            if watch_slip and k % 10 == 0:
                slipped = slipped or self.slip()
            if interrupt is not None and interrupt():
                return False, slipped
        self.step(int(settle / self.dt))
        err = np.linalg.norm(self.wrist_pose()[0] - p1)
        return bool(err < 0.01), slipped
