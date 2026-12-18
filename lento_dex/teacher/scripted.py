"""Scripted closed-loop teacher for I*_dex.

The teacher writes one short Python cell per turn and reads the receipts that
cell returned before writing the next one, just like the policy will. Its
decisions use only what the policy can also observe (receipts, ground()
output) plus a privileged grasp plan (mode, force, approach, heights), which
it writes into the cells as plain numbers.

Recovery behaviours the dataset should teach:
  * re-plan when the object moved since the pre-grasp (re-ground, new pre-grasp)
  * failed closure (missing thumb, or fewer than 2 contacts) -> open, back off, retry
  * slip / object lost during lift or transport -> open, back off, re-grasp
  * on retry: switch to the right grasp mode first, then raise the force

Cells contain no comments or chain-of-thought text, only concise calls.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from lento_dex.ari.spec import Receipt
from lento_dex.sim.tasks import TaskInstance

PRE_DIST = 0.08  # pre-grasp stand-off along the approach direction (m)
LIFT = 0.12
RETREAT = 0.08
MAX_ATTEMPTS = 3
MAX_REPLANS = 2
FORCE_UP = {"soft": "medium", "medium": "firm", "firm": "firm"}
WRONG_MODE = {"bottle_place": "tripod", "peg_place": "power", "cube_clutter": "lateral"}


def _f(x: float) -> str:
    s = f"{x:.3f}".rstrip("0").rstrip(".")
    return s if s not in ("-0", "") else "0"


def grasp_ok(r: Any) -> bool:
    return isinstance(r, Receipt) and r.status == "ok" and "thumb" in r.contacts and len(r.contacts) >= 2


def holding_ok(r: Any) -> bool:
    return isinstance(r, Receipt) and r.status == "ok" and "thumb" in r.contacts and len(r.contacts) >= 2 \
        and not r.slip


class ScriptedTeacher:
    def __init__(self, inst: TaskInstance, sim, *, wrong_mode: bool = False, force: str | None = None):
        self.inst, self.sim = inst, sim
        self.mode = WRONG_MODE[inst.task] if wrong_mode else inst.mode
        self.force = force or inst.force
        self.phase = "reach"
        self.attempts = 1
        self.reach_obj_xy: np.ndarray | None = None
        self.replans = 0
        self.last: list[dict] = []
        self.done = False

    # ---------------------------------------------------------------- cells
    def _pose(self, x: str, y: str, z: str) -> str:
        i = self.inst
        return f'move_pose([{x}, {y}, {z}], approach="{i.approach}", yaw={_f(i.yaw)})'

    def _z(self, offset: float) -> str:
        """Height expression relative to the grounded object centre p[2].

        Heights are never literals taken from hidden object dimensions: the
        policy sees p[2] (ground's output) and only has to learn fixed offsets.
        """
        off = offset + self.inst.grasp_z - self.inst.rest_z
        if abs(off) < 5e-4:
            return "p[2]"
        return f"p[2] {'+' if off > 0 else '-'} {_f(abs(off))}"

    def _pre_offset(self) -> tuple[str, str]:
        i = self.inst
        if i.approach == "side":
            c, s = np.cos(np.radians(i.yaw)), np.sin(np.radians(i.yaw))
            dx, dy = -PRE_DIST * c, -PRE_DIST * s
            fx = f"p[0] {'-' if dx < 0 else '+'} {_f(abs(dx))}" if abs(dx) > 1e-4 else "p[0]"
            fy = f"p[1] {'-' if dy < 0 else '+'} {_f(abs(dy))}" if abs(dy) > 1e-4 else "p[1]"
            return fx, fy
        return "p[0]", "p[1]"

    def _reach_cell(self) -> str:
        i = self.inst
        fx, fy = self._pre_offset()
        z = self._z(0.0 if i.approach == "side" else PRE_DIST)
        self.reach_obj_xy = self._obj_xy()
        return "\n".join([
            f'p = ground("{i.target_desc}")',
            f'set_grasp("{self.mode}", 1.0, "{self.force}")',
            self._pose(fx, fy, z),
        ])

    def _grasp_cell(self) -> str:
        i = self.inst
        return "\n".join([
            f'p = ground("{i.target_desc}")',
            self._pose("p[0]", "p[1]", self._z(0.0)),
            f'set_grasp("{self.mode}", 0.0, "{self.force}")',
        ])

    def _backoff_cell(self) -> str:
        """Open and back off along the approach direction."""
        i = self.inst
        lines = [f'set_grasp("{self.mode}", 1.0, "{self.force}")']
        if i.approach == "side":
            c, s = np.cos(np.radians(i.yaw)), np.sin(np.radians(i.yaw))
            lines.append(f"move_delta({_f(-RETREAT * c)}, {_f(-RETREAT * s)}, 0.03)")
        else:
            lines.append(f"move_delta(0, 0, {_f(RETREAT)})")
        return "\n".join(lines)

    def _obj_xy(self) -> np.ndarray:
        return self.sim.d.xpos[self.sim.m.body(self.inst.target).id][:2].copy()

    # ------------------------------------------------------------ control
    def observe(self, log_entries: list[dict]) -> None:
        self.last = log_entries

    def _last(self, call: str) -> Any:
        for e in reversed(self.last):
            if e["call"] == call:
                return e["raw"]
        return None

    def _fail(self) -> str:
        """Back off (open in the current mode, move clear), then pick the next attempt's mode/force.

        The new mode is applied in the next reach cell, which starts away from the
        object, so the hand never re-shapes next to it.
        """
        cell = self._backoff_cell()
        self.attempts += 1
        if self.attempts > MAX_ATTEMPTS:
            self.phase = "finish"
        else:
            if self.mode != self.inst.mode:
                self.mode = self.inst.mode
            else:
                self.force = FORCE_UP[self.force]
            self.phase = "reach"
        return cell

    def next_cell(self) -> str | None:
        if self.done:
            return None
        i = self.inst
        ph = self.phase

        if ph == "reach":
            self.phase = "grasp"
            return self._reach_cell()

        if ph == "grasp":
            moved = self.reach_obj_xy is not None and np.linalg.norm(self._obj_xy() - self.reach_obj_xy) > 0.015
            if moved:  # the object was disturbed since the pre-grasp: re-plan
                self.replans += 1
                if self.replans > MAX_REPLANS:  # keeps escaping (e.g. knocked over): give up
                    self.phase = "finish"
                    return self.next_cell()
                return self._reach_cell()
            self.phase = "check_grasp"
            return self._grasp_cell()

        if ph == "check_grasp":
            if not grasp_ok(self._last("set_grasp")):
                return self._fail()
            self.phase = "check_lift"
            return f"move_delta(0, 0, {_f(LIFT)})"

        if ph == "check_lift":
            if not holding_ok(self._last("move_delta")):
                return self._fail()
            self.phase = "check_transport"
            return "\n".join([
                'q = ground("green pad")',
                self._pose("q[0]", "q[1]", self._z(i.place_z - i.grasp_z + LIFT)),
            ])

        if ph == "check_transport":
            if not holding_ok(self._last("move_pose")):
                return self._fail()
            self.phase = "release"
            return "\n".join([
                self._pose("q[0]", "q[1]", self._z(i.place_z - i.grasp_z)),
                f'set_grasp("{self.mode}", 1.0, "{self.force}")',
            ])

        if ph == "release":
            self.phase = "finish"
            if i.approach == "side":
                c, s = np.cos(np.radians(i.yaw)), np.sin(np.radians(i.yaw))
                return f"move_delta({_f(-RETREAT * c)}, {_f(-RETREAT * s)}, 0)"
            return f"move_delta(0, 0, {_f(RETREAT)})"

        if ph == "finish":
            self.done = True
            return "finish()"
        raise RuntimeError(f"unknown phase {ph}")
