"""Scripted closed-loop teacher that writes cells in Lento's own API.

It uses a privileged grasp plan (one cell per
decision, recovery by backing off, switching mode, raising force), but every
cell uses the exact surface Lento sees in RPent:

    r = robo.move_pose(target={'query': ..., 'camera': 'agentview', 'offset_xyz': [...]},
                       quaternion_xyzw=[...], gripper=-1, explanation='...')
    r = robo.move_delta(dxyz=[...], gripper='hold', explanation='...')
    r = robo.set_grasp(mode='power', aperture=0.0, force='firm', explanation='...')
    r = robo.finish(status='success', summary='...', explanation='...')

The teacher decides from the TRUE simulator state (it lives in the env
process), but writes only numbers a policy could infer from images and
receipts: Molmo targets on visible object parts plus fixed-looking offsets,
and short corrective move_delta steps measured from the current wrist view.
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from lento_dex.ari.spec import ARIError
from lento_dex.hand.synergy import TCP

PRE_DIST = 0.08  # side stand-off before the final approach (m)
PRE_DIST_TOP = 0.12  # top stand-off: higher, so a Molmo miss on small objects does not hit them
LIFT = 0.12
RETREAT = 0.08
SIDE_DROP = 0.10  # side approach comes down this far beside the object (m)
ALIGN_TOL = 0.012  # pre-grasp position error that triggers a correction cell (m)
MAX_ATTEMPTS = 3
MAX_REPLANS = 2
MAX_ALIGN = 2
FORCE_UP = {"soft": "medium", "medium": "firm", "firm": "firm"}
WRONG_MODE = {"bottle_place": "tripod", "peg_place": "power", "cube_clutter": "lateral"}
EEF_FLIP = np.diag([1.0, -1.0, -1.0])
MODE_WORDS = {
    "power": "wrap the whole hand around",
    "pinch": "pinch with thumb and index fingertips",
    "tripod": "grip with thumb, index and middle fingertips",
    "lateral": "press the thumb against the index side of",
}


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


def _f(x: float, nd: int = 3) -> str:
    s = f"{float(x):.{nd}f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "", "-") else s


def _vec(v) -> str:
    return "[" + ", ".join(_f(x) for x in v) + "]"


def _quat_xyzw(R: np.ndarray) -> list[float]:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, float).flatten())
    if q[0] < 0:  # canonical sign, w >= 0
        q = -q
    return [q[1], q[2], q[3], q[0]]


class LentoTeacher:
    """Writes the next Lento cell from the current privileged sim state."""

    def __init__(self, env, *, wrong_mode: bool = False, force: str | None = None):
        self.env = env
        self.inst = env.inst
        self.mode = WRONG_MODE[self.inst.task] if wrong_mode else self.inst.mode
        self.force = force or self.inst.force
        self.phase = "reach"
        self.attempts = 1
        self.replans = 0
        self.aligns = 0
        self.release_retries = 0
        self.reach_obj_xy: np.ndarray | None = None
        self.done = False
        self.history: list[str] = []

    # ------------------------------------------------------------ geometry
    @property
    def sim(self):
        return self.env.sim

    def _obj_pos(self) -> np.ndarray:
        return self.sim.d.xpos[self.sim.m.body(self.inst.target).id].copy()

    def _top_z(self) -> float:
        """Height of the object's top surface above its centre (ray from above)."""
        m, d = self.sim.m, self.sim.d
        p = self._obj_pos()
        geomid = np.array([-1], dtype=np.int32)
        start = np.array([p[0], p[1], p[2] + 0.5])
        dist = mujoco.mj_ray(m, d, start, np.array([0.0, 0.0, -1.0]), None, 1, self.sim.wrist_body,
                             geomid)
        if dist < 0 or m.geom_bodyid[geomid[0]] != m.body(self.inst.target).id:
            return float(p[2] + self.inst.rest_z)  # fall back: symmetric object
        return float(start[2] - dist)

    def _R_eef(self) -> np.ndarray:
        i = self.inst
        return wrist_rotation(i.approach, i.yaw) @ EEF_FLIP

    def _approach_dir(self) -> np.ndarray:
        i = self.inst
        if i.approach == "side":
            c, s = np.cos(np.radians(i.yaw)), np.sin(np.radians(i.yaw))
            return np.array([c, s, 0.0])
        return np.array([0.0, 0.0, -1.0])

    def _grasp_tcp(self) -> np.ndarray:
        p = self._obj_pos()
        return np.array([p[0], p[1], self.inst.grasp_z - self.inst.rest_z + p[2]])

    def _pre_tcp(self) -> np.ndarray:
        dist = PRE_DIST_TOP if self.inst.approach == "top" else PRE_DIST
        return self._grasp_tcp() - dist * self._approach_dir()

    def _tcp(self) -> np.ndarray:
        return self.env.eef_pose()[0]

    def _holding(self) -> bool:
        c = self.sim.finger_contacts(targets_only=True)
        lifted = self._obj_pos()[2] > self.inst.rest_z + 0.03
        return c["thumb"] and sum(c.values()) >= 2 and lifted

    # --------------------------------------------------------------- cells
    def _desc(self) -> str:
        return self.inst.target_desc

    def _target_query(self) -> str:
        return f"center of the top of the {self._desc()}"

    def _reach_cell(self, keep_yaw: bool = False) -> str:
        """Pre-shape the hand far from the object, then move to the stand-off pose."""
        i = self.inst
        self.reach_obj_xy = self._obj_pos()[:2]
        top = np.array([*self._obj_pos()[:2], self._top_z()])  # where Molmo should point
        off = self._pre_tcp() - top
        R = self._R_eef()
        if keep_yaw and i.approach == "top":  # palm down, current yaw
            x = self.env.eef_pose()[1][:, 0].copy()
            x[2] = 0.0
            if np.linalg.norm(x) > 1e-6:
                x /= np.linalg.norm(x)
                z = R[:, 2]
                R = np.stack([x, np.cross(z, x), z], axis=1)
        q = _quat_xyzw(R)
        how = MODE_WORDS[self.mode]
        shape = (f"r = robo.set_grasp(mode='{self.mode}', aperture=1.0, force='{self.force}', "
                 f"explanation='Open the hand in {self.mode} mode to prepare to {how} the {self._desc()}.')")
        if i.approach != "side":
            return "\n".join([
                shape,
                f"r = robo.move_pose(target={{'query': '{self._target_query()}', 'camera': 'agentview', "
                f"'offset_xyz': {_vec(off)}}}, quaternion_xyzw={_vec(q)}, gripper=-1, "
                f"explanation='Move the open hand palm down to a stand-off pose above the {self._desc()}.')",
            ])
        # side grasp: turn in place first (a sweeping turn near the object knocks it over),
        # then come down beside it from above
        above = off + np.array([0.0, 0.0, SIDE_DROP])
        return "\n".join([
            shape,
            f"r = robo.move_pose(quaternion_xyzw={_vec(q)}, gripper=-1, "
            f"explanation='Turn the open hand in place so the palm faces the {self._desc()} from the side.')",
            f"r = robo.move_pose(target={{'query': '{self._target_query()}', 'camera': 'agentview', "
            f"'offset_xyz': {_vec(above)}}}, gripper=-1, "
            f"explanation='Move the hand above the stand-off point beside the {self._desc()}.')",
            "if r['result']['status'] == 'completed':",
            f"    r = robo.move_delta(dxyz=[0, 0, {_f(-SIDE_DROP)}], gripper=-1, "
            f"explanation='Lower the open hand beside the {self._desc()} to grasp height.')",
        ])

    def _align_cell(self, err: np.ndarray) -> str:
        """Correct the stand-off pose without sweeping through the object: up first, down last."""
        up = np.array([0.0, 0.0, max(err[2], 0.0)])
        side = np.array([err[0], err[1], 0.0])
        down = np.array([0.0, 0.0, min(err[2], 0.0)])
        moves = [(up, "Raise the open hand"), (side, "Shift the open hand sideways"),
                 (down, "Lower the open hand")]
        lines = []
        for v, what in moves:
            if np.linalg.norm(v) < 0.003:
                continue
            lines.append(f"r = robo.move_delta(dxyz={_vec(v)}, gripper=-1, explanation='{what} by "
                         f"{_f(np.linalg.norm(v) * 100, 1)} cm so it is centred on the {self._desc()} "
                         f"before the final approach.')")
        return "\n".join(lines) or self._grasp_cell()

    def _grasp_cell(self) -> str:
        d = self._grasp_tcp() - self._tcp()
        how = MODE_WORDS[self.mode]
        return "\n".join([
            f"r = robo.move_delta(dxyz={_vec(d)}, gripper=-1, "
            f"explanation='Advance the open hand {_f(np.linalg.norm(d) * 100, 1)} cm onto the "
            f"{self._desc()}.')",
            "if r['result']['status'] == 'completed':",
            f"    r = robo.set_grasp(mode='{self.mode}', aperture=0.0, force='{self.force}', "
            f"explanation='Close to {how} the {self._desc()} with {self.force} force and check "
            f"finger contacts.')",
        ])

    def _lift_cell(self) -> str:
        return (f"r = robo.move_delta(dxyz=[0, 0, {_f(LIFT)}], gripper='hold', "
                f"explanation='Lift the {self._desc()} {_f(LIFT * 100, 0)} cm while holding the grasp.')")

    def _transport_cell(self) -> str:
        i = self.inst
        in_hand = self._tcp() - self._obj_pos()
        goal_obj = np.array([i.pad_pos[0], i.pad_pos[1], i.rest_z + 0.01 + LIFT])
        pad_surface = np.array([i.pad_pos[0], i.pad_pos[1], 0.0])
        off = goal_obj + in_hand - pad_surface
        return (f"r = robo.move_pose(target={{'query': 'center of the green circular pad', "
                f"'camera': 'agentview', 'offset_xyz': {_vec(off)}}}, gripper='hold', "
                f"explanation='Carry the held {self._desc()} to a point above the green pad.')")

    def _place_cell(self) -> str:
        i = self.inst
        dz = (i.rest_z + 0.008) - self._obj_pos()[2]
        return "\n".join([
            f"r = robo.move_delta(dxyz=[0, 0, {_f(dz)}], gripper='hold', "
            f"explanation='Lower the {self._desc()} onto the green pad.')",
            "if r['result']['status'] == 'completed':",
            f"    r = robo.set_grasp(mode='{self.mode}', aperture=1.0, force='{self.force}', "
            f"explanation='Open the hand to release the {self._desc()} on the pad.')",
        ])

    def _retreat_cell(self) -> str:
        back = -RETREAT * self._approach_dir()
        if self.inst.approach == "top":
            back = np.array([0.0, 0.0, RETREAT])
        else:
            back[2] = 0.03
        return (f"r = robo.move_delta(dxyz={_vec(back)}, gripper='hold', "
                f"explanation='Back the open hand away from the {self._desc()} without touching it.')")

    def _backoff_cell(self, why: str) -> str:
        back = -RETREAT * self._approach_dir()
        if self.inst.approach == "top":
            back = np.array([0.0, 0.0, RETREAT])
        else:
            back[2] = 0.03
        return "\n".join([
            f"r = robo.set_grasp(mode='{self.mode}', aperture=1.0, force='{self.force}', "
            f"explanation='{why} Open the hand to let go of the {self._desc()}.')",
            f"r = robo.move_delta(dxyz={_vec(back)}, gripper='hold', "
            f"explanation='Back away from the {self._desc()} to retry the grasp.')",
        ])

    def _finish_cell(self, ok: bool) -> str:
        if ok:
            return (f"r = robo.finish(status='success', summary='The {self._desc()} rests on the "
                    f"green pad.', explanation='Task success is confirmed.')")
        return (f"r = robo.finish(status='stuck', summary='Could not place the {self._desc()}.', "
                f"explanation='Attempts exhausted.')")

    # ----------------------------------------------------------- decisions
    def _fail(self, why: str) -> str:
        cell = self._backoff_cell(why)
        self.attempts += 1
        if self.attempts > MAX_ATTEMPTS:
            self.phase = "give_up"
        else:
            if self.mode != self.inst.mode:
                self.mode = self.inst.mode
            else:
                self.force = FORCE_UP[self.force]
            self.phase = "reach"
            self.aligns = 0
        return cell

    def next_cell(self) -> str:
        cell = self._decide()
        self.history.append(cell)
        return cell

    def _decide(self) -> str:
        env = self.env
        if self.done:
            return self._finish_cell(env.check_success())
        ph = self.phase

        if ph == "reach":
            self.phase = "align"
            return self._reach_cell()

        if ph == "align":
            moved = np.linalg.norm(self._obj_pos()[:2] - self.reach_obj_xy) > 0.015
            if moved:  # disturbed since the reach: plan again
                self.replans += 1
                if self.replans > MAX_REPLANS:
                    self.phase = "give_up"
                    return self._decide()
                return self._reach_cell()
            err = self._pre_tcp() - self._tcp()
            if np.linalg.norm(err) > ALIGN_TOL and self.aligns < MAX_ALIGN:
                self.aligns += 1
                return self._align_cell(err)
            self.phase = "check_grasp"
            return self._grasp_cell()

        if ph == "check_grasp":
            r = env.last_grasp or {}
            contacts = r.get("contacts", [])
            if "thumb" not in contacts or len(contacts) < 2:
                return self._fail("The grasp did not close on the object with the thumb and another finger.")
            self.phase = "check_lift"
            return self._lift_cell()

        if ph == "check_lift":
            if not self._holding():
                return self._fail("The object is not held after lifting.")
            self.phase = "check_transport"
            return self._transport_cell()

        if ph == "check_transport":
            if not self._holding():
                return self._fail("The object was lost during the transfer.")
            self.phase = "check_place"
            return self._place_cell()

        if ph == "check_place":
            self.phase = "check_release"
            return self._retreat_cell()

        if ph == "check_release":
            for _ in range(10):  # let the object settle (up to 2 s) before judging
                if env.check_success():
                    break
                env.sim.step(int(0.2 / env.sim.dt))
            if env.check_success():
                self.done = True
                return self._finish_cell(True)
            rep = env.success_report()
            if rep["on_pad"] and not rep["released"] and self.release_retries < 1:
                self.release_retries += 1  # still touching it: open fully and back off further
                return "\n".join([
                    f"r = robo.set_grasp(mode='{self.mode}', aperture=1.0, force='soft', "
                    f"explanation='A finger still touches the {self._desc()}; open the hand fully.')",
                    self._retreat_cell(),
                ])
            off_pad = not rep["on_pad"]
            if off_pad and self._obj_pos()[2] < self.inst.rest_z + 0.02 and self.attempts < MAX_ATTEMPTS:
                self.attempts += 1  # dropped next to the pad: pick it up again
                self.phase = "reach"
                return self._decide()
            self.phase = "give_up"
            return self._decide()

        if ph == "give_up":
            self.done = True
            env.give_up()
            return self._finish_cell(False)
        raise RuntimeError(f"unknown phase {ph}")

    # ------------------------------------------------- DAgger: label any state
    def relabel(self) -> tuple[str | None, str]:
        """The cell the teacher would write NOW, judged only from the current state.

        Used when another policy (Lento-Dex) drove the episode into this state. Reads the
        sim but never changes it. Returns (cell, situation); cell is None where the
        teacher has no recovery (toppled upright object): such states get no label.
        """
        sim, i = self.sim, self.inst
        self.mode, self.force = i.mode, i.force  # the correct choice for this object
        obj, tcp = self._obj_pos(), self._tcp()
        rep = self.env.success_report()
        c = sim.finger_contacts(targets_only=True)
        n_touch = sum(c.values())
        grip_ok = c["thumb"] and n_touch >= 2
        lifted = obj[2] - i.rest_z
        closed = float(sim.ctrl.target) < 0.5
        to_pad = np.linalg.norm(obj[:2] - np.asarray(i.pad_pos[:2]))
        R_now = self.env.eef_pose()[1]
        if i.approach == "top":  # from above any yaw works: only the palm direction matters
            ang = float(np.arccos(np.clip(np.dot(self._R_eef()[:, 2], R_now[:, 2]), -1, 1)))
        else:
            ang = float(np.arccos(np.clip((np.trace(self._R_eef().T @ R_now) - 1) / 2, -1, 1)))
        self.last_diag = {"err_pre": [round(float(v), 3) for v in self._pre_tcp() - tcp], "ang": round(ang, 3),
                          "mode": sim.ctrl.mode, "closed": closed, "contacts": [k for k, v in c.items() if v]}

        if self.env.check_success():
            if np.linalg.norm(tcp - obj) < 0.09:
                return self._retreat_cell(), "success_retreat"
            return self._finish_cell(True), "success"
        if i.upright and not rep["upright"]:
            return None, "toppled"
        if grip_ok and lifted > 0.03:  # holding it in the air
            if to_pad < 0.02 and lifted > 0.04:
                return self._place_cell(), "place"
            if to_pad < 0.02:
                return "\n".join([
                    f"r = robo.set_grasp(mode='{sim.ctrl.mode}', aperture=1.0, force='{sim.ctrl.force}', "
                    f"explanation='Open the hand to release the {self._desc()} on the pad.')",
                    self._retreat_cell()]), "release"
            if lifted < LIFT - 0.03:
                dz = i.rest_z + 0.01 + LIFT - obj[2]
                return (f"r = robo.move_delta(dxyz=[0, 0, {_f(dz)}], gripper='hold', explanation='Lift the "
                        f"{self._desc()} {_f(dz * 100, 0)} cm while holding the grasp.')"), "lift"
            return self._transport_cell(), "transport"
        if closed or n_touch:
            if grip_ok and lifted < 0.03 and sim.ctrl.mode == i.mode and to_pad > 0.03:
                return self._lift_cell(), "lift_after_grasp"
            if rep["on_pad"] and to_pad < 0.03:
                return "\n".join([
                    f"r = robo.set_grasp(mode='{sim.ctrl.mode}', aperture=1.0, force='soft', "
                    f"explanation='A finger still touches the {self._desc()}; open the hand fully.')",
                    self._retreat_cell()]), "release_retry"
            why = ("The grasp did not close on the object with the thumb and another finger."
                   if lifted < 0.03 else "The object is not held securely.")
            return self._backoff_cell(why), "backoff"
        # hand open and free
        if rep["on_pad"] and rep["released"]:  # placed but still moving: step away and let it settle
            return (f"r = robo.move_delta(dxyz=[0, 0, 0.05], gripper='hold', explanation='Raise the open hand "
                    f"5 cm and let the {self._desc()} settle on the pad.')"), "settle"
        if sim.ctrl.mode != i.mode or ang > 0.2:
            cell = self._reach_cell(keep_yaw=True)
            near = np.linalg.norm(tcp[:2] - obj[:2]) < 0.10 and tcp[2] < self._top_z() + 0.05
            if near:  # turning or re-shaping right next to the object would hit it: rise first
                up = self._top_z() + 0.08 - tcp[2]
                cell = (f"r = robo.move_delta(dxyz=[0, 0, {_f(up)}], gripper=-1, explanation='Raise the "
                        f"open hand {_f(up * 100, 1)} cm clear of the {self._desc()} before re-planning.')\n" + cell)
            return cell, "reach"
        if np.linalg.norm(self._grasp_tcp() - tcp) < 0.015:
            how = MODE_WORDS[self.mode]
            return (f"r = robo.set_grasp(mode='{self.mode}', aperture=0.0, force='{self.force}', "
                    f"explanation='Close to {how} the {self._desc()} with {self.force} force and check "
                    f"finger contacts.')"), "close"
        err = self._pre_tcp() - tcp
        if np.linalg.norm(err) <= ALIGN_TOL:
            return self._grasp_cell(), "grasp"
        seg = self._grasp_tcp() - self._pre_tcp()  # part-way along the final approach: keep going
        t = float(np.dot(tcp - self._pre_tcp(), seg) / np.dot(seg, seg))
        if 0.0 < t < 1.0 and np.linalg.norm(self._pre_tcp() + t * seg - tcp) < ALIGN_TOL:
            return self._grasp_cell(), "grasp_continue"
        if np.linalg.norm(err) < 0.04:
            return self._align_cell(err), "align"
        return self._reach_cell(keep_yaw=True), "reach"

    def summary(self) -> dict[str, Any]:
        return {"attempts": self.attempts, "replans": self.replans, "mode": self.mode,
                "force": self.force, "phase": self.phase, "n_cells": len(self.history)}
