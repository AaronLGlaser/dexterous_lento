"""Postural-synergy grasp controller for the Allegro hand.

Each grasp mode is a 1-DoF eigengrasp: a straight line in joint space from a
"closed" posture (aperture 0) to an "open" pre-shape (aperture 1). Fingers that
take no part in a mode are parked at a fixed posture.

Control runs at the sim rate (500 Hz). Each active finger moves along its own
copy of the synergy coordinate s_f toward the commanded aperture. When a
closing finger touches the object it halts. Its target is then set slightly
past the contact posture so that a position actuator (torque ~= kp * error)
squeezes with roughly the commanded torque limit. The hand therefore conforms
passively to the object's shape, and grip force is set by `force`.

Joint order follows MuJoCo Menagerie's Allegro model: ff(index), mf(middle),
rf(ring), th(thumb), 4 joints each. Finger joints are [abduction, mcp, pip,
dip]. Thumb joints are [rotation/opposition, abduction, mcp, ip].

The pinch, tripod and power postures come from inverse kinematics
(scripts/design_postures.py); the lateral posture was never tuned.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from lento_dex.ari.spec import FINGERS, FORCE_LEVELS, GRASP_MODES, MODE_FINGERS

# Allegro joint-block order -> our finger names
ALLEGRO_FINGER_ORDER: tuple[str, ...] = ("index", "middle", "ring", "thumb")
FINGER_SLICE: dict[str, slice] = {f: slice(4 * i, 4 * i + 4) for i, f in enumerate(ALLEGRO_FINGER_ORDER)}
N_JOINTS = 16

# Nominal joint limits from the Allegro URDF/Menagerie model (rad). The sim
# overwrites these with the limits read from the loaded model.
FINGER_LIMITS = np.array([[-0.47, 0.47], [-0.196, 1.61], [-0.174, 1.709], [-0.227, 1.618]])
THUMB_LIMITS = np.array([[0.263, 1.396], [-0.105, 1.163], [-0.189, 1.644], [-0.162, 1.719]])

TUCKED = [0.0, 1.45, 1.55, 1.40]  # finger curled out of the way

# mode -> finger -> (closed posture, open posture). Fingers absent from
# MODE_FINGERS[mode] use the closed posture as a fixed park posture.
POSTURES: dict[str, dict[str, tuple[list[float], list[float]]]] = {
    # pinch/tripod/power: solved by scripts/design_postures.py (per-finger IK on pad targets)
    "pinch": {
        "index": ([-0.024, 1.316, 1.227, 0.694], [-0.100, 0.454, 1.522, 0.983]),
        "middle": (TUCKED, TUCKED),
        "ring": (TUCKED, TUCKED),
        "thumb": ([1.180, 0.183, 0.990, 0.472], [0.444, 1.163, 1.057, 1.515]),
    },
    "tripod": {
        "index": ([-0.079, 1.323, 1.220, 0.690], [-0.163, 0.465, 1.514, 0.978]),
        "middle": ([0.055, 1.350, 1.206, 0.680], [0.064, 0.475, 1.536, 0.984]),
        "ring": (TUCKED, TUCKED),
        "thumb": ([1.359, 0.225, 1.020, 0.468], [0.645, 1.163, 1.124, 1.522]),
    },
    "power": {
        "index": ([0.018, 0.989, 1.307, 0.782], [-0.027, 0.099, 0.831, 0.708]),
        "middle": ([0.000, 1.023, 1.299, 0.772], [0.000, 0.086, 0.882, 0.743]),
        "ring": ([-0.018, 0.989, 1.307, 0.782], [0.027, 0.099, 0.831, 0.708]),
        "thumb": ([1.050, 0.550, 0.973, 1.058], [0.263, 1.125, 0.709, 1.719]),
    },
    "lateral": {
        # index is a pre-curled anvil; the thumb pad closes onto its side
        "index": ([0.00, 1.35, 1.20, 0.80], [0.00, 1.35, 1.20, 0.80]),
        "thumb": ([0.40, 1.10, 0.60, 0.40], [0.40, 0.45, 0.00, 0.00]),
        "middle": (TUCKED, TUCKED),
        "ring": (TUCKED, TUCKED),
    },
}

# Dynamic TCP per mode, in the wrist frame (x = finger direction, -z = palm
# normal, +y = thumb side). move_pose places this point, not the wrist, at the
# commanded pose. pinch/tripod: centre between the closing pads (= IK grasp
# centre G). power: under the knuckles, where the finger curl wraps a ~3 cm radius
# cylinder; used as a side grasp (palm vertical) on upright objects.
# lateral: between the thumb pad and the index side.
TCP: dict[str, tuple[float, float, float]] = {
    "pinch": (-0.010, 0.040, -0.072),
    "tripod": (-0.010, 0.020, -0.072),
    "power": (0.005, 0.000, -0.045),
    "lateral": (-0.020, 0.040, -0.060),  # TODO calibrate with lateral task
}

# Fingers that move along the synergy (as opposed to fixed/anvil fingers)
MOVING_FINGERS: dict[str, tuple[str, ...]] = {
    "pinch": ("thumb", "index"),
    "tripod": ("thumb", "index", "middle"),
    "power": ("thumb", "index", "middle", "ring"),
    "lateral": ("thumb",),
}

# Per-joint squeeze torque limit (N*m). Allegro joints saturate around 0.7.
FORCE_TORQUE: dict[str, float] = {"soft": 0.12, "medium": 0.30, "firm": 0.55}

APERTURE_SPEED = 1.5  # synergy units per second (open->closed in ~0.67 s)


def _closed_open(mode: str, finger: str) -> tuple[np.ndarray, np.ndarray]:
    c, o = POSTURES[mode][finger]
    return np.asarray(c, float), np.asarray(o, float)


def posture(mode: str, aperture: float | dict[str, float]) -> np.ndarray:
    """Joint-space posture (16,) for a mode at a scalar or per-finger aperture."""
    q = np.zeros(N_JOINTS)
    for f in ALLEGRO_FINGER_ORDER:
        a = aperture[f] if isinstance(aperture, dict) else aperture
        c, o = _closed_open(mode, f)
        q[FINGER_SLICE[f]] = c + float(a) * (o - c)
    return q


@dataclass
class FingerState:
    s: float = 1.0  # current synergy coordinate (1 open, 0 closed)
    halted: bool = False  # stopped on contact
    s_contact: float = 1.0


@dataclass
class SynergyController:
    kp: float = 1.0  # actuator position gain (N*m/rad); set from the sim model
    mode: str = "power"
    target: float = 1.0
    force: str = "medium"
    fingers: dict[str, FingerState] = field(default_factory=lambda: {f: FingerState() for f in FINGERS})

    def __post_init__(self) -> None:
        assert set(POSTURES) == set(GRASP_MODES)
        for m in GRASP_MODES:
            assert set(MOVING_FINGERS[m]) <= set(MODE_FINGERS[m])

    # ------------------------------------------------------------------
    def command(self, mode: str, aperture: float, force: str) -> None:
        """Start executing set_grasp(mode, aperture, force)."""
        assert mode in GRASP_MODES and force in FORCE_LEVELS and 0.0 <= aperture <= 1.0
        if mode != self.mode:
            # Changing mode: move to the new mode's posture at the *current*
            # mean aperture. It opens fully first if anything is in contact,
            # so the hand never re-shapes while squeezing.
            any_contact = any(st.halted for st in self.fingers.values())
            s0 = 1.0 if any_contact else float(np.mean([st.s for st in self.fingers.values()]))
            for st in self.fingers.values():
                st.s, st.halted, st.s_contact = s0, False, s0
            self.mode = mode
        self.target = float(aperture)
        self.force = force
        for st in self.fingers.values():
            if st.halted and self.target >= st.s_contact:
                st.halted = False  # any non-closing command releases the squeeze
                st.s = st.s_contact

    def squeeze_ds(self, finger: str) -> float:
        """Synergy offset past contact that yields ~FORCE_TORQUE on the stiffest joint."""
        c, o = _closed_open(self.mode, finger)
        span = float(np.max(np.abs(o - c)))
        if span < 1e-6:
            return 0.0
        return FORCE_TORQUE[self.force] / (self.kp * span)

    def step(self, dt: float, contact: dict[str, bool]) -> np.ndarray:
        """Advance one control tick; returns joint position targets (16,)."""
        moving = MOVING_FINGERS[self.mode]
        per_finger: dict[str, float] = {}
        for f in ALLEGRO_FINGER_ORDER:
            st = self.fingers[f]
            if f not in moving:
                per_finger[f] = 0.0  # park/anvil posture == "closed" entry
                continue
            closing = self.target < st.s
            if closing and not st.halted and contact.get(f, False):
                st.halted, st.s_contact = True, st.s
            if st.halted:
                per_finger[f] = max(0.0, st.s_contact - self.squeeze_ds(f))
                continue
            step = APERTURE_SPEED * dt
            st.s = st.s - min(step, st.s - self.target) if closing else min(self.target, st.s + step)
            per_finger[f] = st.s
        return posture(self.mode, per_finger)

    def settled(self) -> bool:
        """True once every moving finger is halted on contact or at its target."""
        return all(
            self.fingers[f].halted or abs(self.fingers[f].s - self.target) < 1e-6 for f in MOVING_FINGERS[self.mode]
        )

    def halted_fingers(self) -> list[str]:
        return [f for f in MOVING_FINGERS[self.mode] if self.fingers[f].halted]
