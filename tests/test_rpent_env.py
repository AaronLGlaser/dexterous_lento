"""The Allegro env must honour the LIBERO conventions Lento's toolkit assumes."""

import numpy as np
import pytest

from lento_dex.rpent_env.allegro_env import AllegroLiberoEnv


@pytest.fixture(scope="module")
def env():
    e = AllegroLiberoEnv("allegro_grasp", task=0, seed=3)
    yield e
    e.close()


def _lento_backproject(rgb_bu, depth_bu, meta):
    """Same math as robots/libero/lento/observation.py (convert_libero_rgbd)."""
    near, far = meta["depth_near"], meta["depth_far"]
    d = np.asarray(depth_bu, np.float64).squeeze()
    metric = (near / (1.0 - d * (1.0 - near / far)))[::-1]
    K, T = np.asarray(meta["intrinsic_K"]), np.asarray(meta["extrinsic_cam2world"])
    h, w = metric.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    x = (u - K[0, 2]) * metric / K[0, 0]
    y = (v - K[1, 2]) * metric / K[1, 1]
    cam = np.stack([x, y, metric], -1)
    return np.asarray(rgb_bu)[::-1], cam @ T[:3, :3].T + T[:3, 3]


def test_initial_pose_is_libero_gripper_down(env):
    raw = env.raw_obs()
    q = raw["robot0_eef_quat"]  # xyzw; LIBERO gripper-down at yaw 0 = 180 deg about x
    assert abs(abs(q[0]) - 1.0) < 0.05, q
    assert raw["robot0_hand"]["grasp_mode"] == "power"


def test_depth_backprojects_onto_target(env):
    for cam in ("agentview", "robot0_eye_in_hand"):
        rgb, depth = env.render_camera(cam, 512, 512, depth=True)
        assert rgb.shape == (512, 512, 3) and depth.shape[:2] == (512, 512)
        assert 0.0 <= depth.min() and depth.max() <= 1.0
    rgb, depth = env.render_camera("agentview", 512, 512, depth=True)
    meta = env.get_camera_meta("agentview", 512, 512)
    _, world = _lento_backproject(rgb, depth, meta)
    # project the target body centre into the top-down image and look it up
    m, d = env.sim.m, env.sim.d
    p = d.xpos[m.body(env.inst.target).id]
    T = np.asarray(meta["extrinsic_cam2world"])
    pc = T[:3, :3].T @ (p - T[:3, 3])
    K = meta["intrinsic_K"]
    u, v = int(K[0, 0] * pc[0] / pc[2] + K[0, 2]), int(K[1, 1] * pc[1] / pc[2] + K[1, 2])
    hit = world[v, u]
    # the visible surface point lies on the object, i.e. within its size of the centre
    assert np.linalg.norm(hit - p) < 0.06, (hit, p)


def test_step_moves_tcp_like_osc(env):
    p0 = env.raw_obs()["robot0_eef_pos"].copy()
    target = p0 + np.array([0.05, 0.0, -0.03])
    for _ in range(60):  # Lento move_to servo: step_clip 0.025, action_scale 0.05
        cur = env.raw_obs()["robot0_eef_pos"]
        diff = target - cur
        if np.linalg.norm(diff) < 0.012:
            break
        a = np.zeros(7)
        a[:3] = np.clip(np.clip(diff, -0.025, 0.025) / 0.05, -1, 1)
        env.step(a)
    assert np.linalg.norm(env.raw_obs()["robot0_eef_pos"] - target) < 0.012
    q0 = env.raw_obs()["robot0_eef_quat"]
    a = np.zeros(7)
    a[5] = 1.0  # +0.1 rad about world z per step (ROT_SCALE)
    for _ in range(3):
        env.step(a)
    for _ in range(10):
        env.step(np.zeros(7))
    q1 = env.raw_obs()["robot0_eef_quat"]
    # yaw (LIBERO: atan2(R10, R00)) increased by about 0.3 rad
    import mujoco

    def yaw(q):  # q is xyzw
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, np.array([q[3], q[0], q[1], q[2]]))
        R = R.reshape(3, 3)
        return np.arctan2(R[1, 0], R[0, 0])

    assert abs((yaw(q1) - yaw(q0)) - 0.3) < 0.08, (yaw(q0), yaw(q1))


def test_set_grasp_and_contacts(env):
    out = env.set_grasp("power", 0.0, "medium")
    rec = out["receipt"]
    assert rec["grasp_mode"] == "power" and rec["settled"] in (True, False)
    pads = env.get_pad_contacts()
    assert pads["available"] and set(pads["contacts"]) == {"left", "right"}
    assert out["obs"]["states"].shape == (8,)
