import numpy as np

from lento_dex.ari.spec import GRASP_MODES
from lento_dex.hand.synergy import (
    FINGER_LIMITS,
    FINGER_SLICE,
    THUMB_LIMITS,
    SynergyController,
    posture,
)

DT = 0.002


def run(ctrl, ticks, contact=None):
    q = None
    for _ in range(ticks):
        q = ctrl.step(DT, contact or {})
    return q


def test_postures_within_nominal_limits():
    for mode in GRASP_MODES:
        for a in (0.0, 0.5, 1.0):
            q = posture(mode, a)
            for f, sl in FINGER_SLICE.items():
                lim = THUMB_LIMITS if f == "thumb" else FINGER_LIMITS
                assert np.all(q[sl] >= lim[:, 0] - 1e-9) and np.all(q[sl] <= lim[:, 1] + 1e-9), (mode, a, f)


def test_free_close_reaches_closed_posture():
    c = SynergyController(kp=3.0, mode="pinch")
    c.command("pinch", 0.0, "medium")
    q = run(c, 1000)
    assert c.settled() and np.allclose(q, posture("pinch", 0.0))


def test_finger_halts_on_contact_and_squeezes():
    c = SynergyController(kp=3.0, mode="power")
    c.command("power", 0.0, "firm")
    run(c, 100)  # partially closed
    q = run(c, 1000, contact={"index": True, "thumb": True})
    assert set(c.halted_fingers()) == {"index", "thumb"}
    assert c.settled()
    s_idx = c.fingers["index"].s_contact
    assert 0.3 < s_idx < 1.0
    # index target lies just past the contact posture, middle closed fully
    expected = posture("power", {"index": s_idx - c.squeeze_ds("index"), "middle": 0, "ring": 0, "thumb": 0})
    assert np.allclose(q[FINGER_SLICE["index"]], expected[FINGER_SLICE["index"]])
    assert np.allclose(q[FINGER_SLICE["middle"]], posture("power", 0.0)[FINGER_SLICE["middle"]])


def test_opening_releases_halted_fingers():
    c = SynergyController(kp=3.0, mode="pinch")
    c.command("pinch", 0.0, "soft")
    run(c, 100, contact={"index": True, "thumb": True})
    assert c.halted_fingers()
    c.command("pinch", 1.0, "soft")
    q = run(c, 1000)
    assert not c.halted_fingers() and np.allclose(q, posture("pinch", 1.0))


def test_mode_switch_while_grasping_opens_first():
    c = SynergyController(kp=3.0, mode="pinch")
    c.command("pinch", 0.0, "medium")
    run(c, 100, contact={"index": True})
    c.command("power", 0.3, "medium")
    assert c.mode == "power" and all(st.s == 1.0 for st in c.fingers.values())
    run(c, 1000)
    assert c.settled()
