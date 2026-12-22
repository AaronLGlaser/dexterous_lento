"""Allegro hand simulation that answers RPent's LIBERO env protocol.

Lento's LIBERO toolkit talks to its simulator through a small RPC surface
(reset / step / raw_obs / render_camera / get_camera_meta / check_success /
get_pad_contacts / get_task_language). This class implements that surface on
top of our MuJoCo Allegro scene, so Lento's own move_pose / move_delta / ground
code drives the hand unchanged. The one new call is set_grasp.

Conventions copied from LIBERO + robosuite so Lento's habits carry over:
- 20 Hz control steps. Action = 7 numbers: xyz delta (x 0.05 m), rotation
  vector delta in world axes (x 0.10 rad, see ROT_SCALE), then gripper (-1 open, +1 close, 0 hold).
  Deltas are applied to the MEASURED pose, like robosuite's OSC controller.
- The end-effector ("eef") point is the grasp centre (TCP) of the current
  grasp mode, not the wrist. Its frame is R_wrist @ diag(1, -1, -1), so with
  the palm facing down and fingers along +x the quaternion is the LIBERO
  "gripper down, yaw 0" pose (eef z = approach direction).
- render_camera returns bottom-up RGB and an OpenGL [0, 1] depth buffer;
  get_camera_meta returns near/far, K and the OpenCV-convention cam2world.
"""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from lento_dex.ari.spec import FINGERS, FORCE_LEVELS, GRASP_MODES
from lento_dex.hand.synergy import TCP
from lento_dex.sim import scene as scene_mod
from lento_dex.sim.hand_sim import HandSim
from lento_dex.sim.tasks import TASKS, success, success_report
from lento_dex.sim.zeroshot_tasks import ZEROSHOT_ORDER, ZEROSHOT_TASKS

CONTROL_DT = 0.05  # s per env step (LIBERO / robosuite control_freq = 20 Hz)
POS_SCALE = 0.05  # m per unit action
ROT_SCALE = 0.10  # rad per unit action. Lento's servos send increment / 0.10 (LENTO_ROT_ACTION_SCALE),
# so this makes one step rotate by exactly the requested increment (a stiff mocap
# weld reaches its goal in one step, unlike robosuite's OSC with its 0.5 rad range)
EEF_FLIP = np.diag([1.0, -1.0, -1.0])  # wrist frame -> LIBERO-style eef frame
CAMERA_MAP = {"agentview": "overhead", "robot0_eye_in_hand": "wrist_cam"}
STEP_IMAGE = 128  # per-step video frame size (main_images); boundary images are 512
TASK_ORDER = ("bottle_place", "peg_place", "cube_clutter")
SUITES = {"allegro_grasp": TASK_ORDER}
for _t in TASK_ORDER:
    SUITES[f"allegro_{_t}"] = (_t,)
SUITES["allegro_zeroshot"] = ZEROSHOT_ORDER  # never trained on: see lento_dex/sim/zeroshot_tasks.py
ALL_TASKS = {**TASKS, **ZEROSHOT_TASKS}
HAND_CONTACTS_SCHEMA = "lento_dex.hand_contacts.v1"
PERTURBATIONS = ("shift", "wrong_mode", "underforce")


def _quat_wxyz_to_xyzw(q: np.ndarray) -> np.ndarray:
    return np.array([q[1], q[2], q[3], q[0]], dtype=float)


def _mat2quat_wxyz(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=float).flatten())
    return q


def _rotvec_to_mat(v: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(v))
    if angle < 1e-12:
        return np.eye(3)
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.asarray(v, float) / angle, angle)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def _mat_to_rotvec(R: np.ndarray) -> np.ndarray:
    q = _mat2quat_wxyz(R)
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


class AllegroLiberoEnv:
    """One Allegro task instance with the LIBERO env RPC surface."""

    def __init__(self, suite: str, task: int, seed: int, max_episode_steps: int = 10000,
                 teacher: bool = False, perturb: str | None = "auto", p_perturb: float = 0.25):
        if suite not in SUITES:
            raise ValueError(f"unknown Allegro suite {suite!r}; known: {sorted(SUITES)}")
        tasks = SUITES[suite]
        self.suite, self.task_index, self.seed = suite, int(task), int(seed)
        self.task_name = tasks[self.task_index % len(tasks)]
        self.max_episode_steps = int(max_episode_steps)
        self.sim: HandSim | None = None
        self.inst = None
        self.control_steps = 0
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        # scripted teacher (data generation only): lives here to read the true sim state
        self.use_teacher, self.perturb_cfg, self.p_perturb = teacher, perturb, p_perturb
        self.teacher = None
        self.perturbation: str | None = None
        self.reset()

    # ------------------------------------------------------------ episode
    def reset(self) -> tuple[dict, dict]:
        for k in range(50):  # rare layouts leave no room for the pad: draw again, deterministically
            rng = np.random.default_rng([self.seed, self.task_index, 7, k])
            try:
                self.inst = ALL_TASKS[self.task_name](rng)
                break
            except RuntimeError:
                continue
        else:
            raise RuntimeError(f"no valid layout for {self.task_name} seed {self.seed}")
        model, data = scene_mod.load(self.inst.spec)
        self._close_renderers()
        goal = self.inst.params.get("goal") or {}
        self.sim = HandSim(model, data, target_objects=goal.get("targets", [self.inst.target]))
        self.sim.ctrl.command("power", 1.0, "medium")
        self.sim.step(int(0.3 / self.sim.dt))  # settle objects and the open hand
        self.control_steps = 0
        self._terminated = False
        self._truncated = False
        self.last_grasp: dict | None = None
        self._shift_pending = False
        if self.use_teacher:
            self._setup_teacher(rng)
        return self._obs(), {}

    def _setup_teacher(self, rng) -> None:
        from lento_dex.teacher.lento_teacher import LentoTeacher

        perturb = self.perturb_cfg
        if perturb == "auto":
            perturb = str(rng.choice(PERTURBATIONS)) if rng.random() < self.p_perturb else None
        self.perturbation = perturb
        if perturb == "underforce":
            gid = self.sim.m.geom(f"{self.inst.target}_geom").id
            self.sim.m.geom_friction[gid, 0] *= 0.5
        self._shift_pending = perturb == "shift"
        self._shift_rng = rng
        self.teacher = LentoTeacher(self, wrong_mode=perturb == "wrong_mode",
                                    force="soft" if perturb == "underforce" else None)

    def _maybe_shift(self) -> None:
        """Mid-reach disturbance: shove the object once the hand is near the stand-off pose."""
        t = self.teacher
        if not self._shift_pending or t is None or t.phase != "align":
            return
        if np.linalg.norm(self.eef_pose()[0] - t._pre_tcp()) > 0.05:
            return
        m, d, rng = self.sim.m, self.sim.d, self._shift_rng
        j = m.body(self.inst.target).jntadr[0]
        a, v = m.jnt_qposadr[j], m.jnt_dofadr[j]
        ang = rng.uniform(0, 2 * np.pi)
        d.qpos[a:a + 2] += rng.uniform(0.03, 0.06) * np.array([np.cos(ang), np.sin(ang)])
        d.qvel[v:v + 6] = 0
        mujoco.mj_forward(m, d)
        self._shift_pending = False

    def give_up(self) -> None:
        """Teacher exhausted its attempts: end the episode (truncated) like a spent budget."""
        self._truncated = True

    def _done_flags(self) -> tuple[bool, bool]:
        if not self._terminated and success(self.sim, self.inst):
            self._terminated = True  # LIBERO ends the episode on task success
        if self.control_steps >= self.max_episode_steps:
            self._truncated = True
        return self._terminated, self._truncated

    def step(self, action) -> tuple[dict, float, bool, bool, dict]:
        a = np.asarray(action, dtype=float).reshape(-1)
        if a.shape != (7,) or not np.all(np.isfinite(a)):
            raise ValueError(f"action must be 7 finite numbers, got {a!r}")
        a = np.clip(a, -1.0, 1.0)
        sim = self.sim
        p_w, R_w = self._wrist_pose()
        tcp = np.asarray(TCP[sim.ctrl.mode])
        p_tcp = p_w + R_w @ tcp
        R_goal = _rotvec_to_mat(a[3:6] * ROT_SCALE) @ R_w
        p_tcp_goal = p_tcp + a[:3] * POS_SCALE
        p_w_goal = p_tcp_goal - R_goal @ tcp
        sim.d.mocap_pos[sim.mocap_id] = p_w_goal
        sim.d.mocap_quat[sim.mocap_id] = _mat2quat_wxyz(R_goal)
        if a[6] < -0.5:
            sim.ctrl.command(sim.ctrl.mode, 1.0, sim.ctrl.force)
        elif a[6] > 0.5:
            sim.set_force(sim.ctrl.force)
            sim.ctrl.command(sim.ctrl.mode, 0.0, sim.ctrl.force)
        sim.step(int(round(CONTROL_DT / sim.dt)))
        self.control_steps += 1
        self._maybe_shift()
        term, trunc = self._done_flags()
        return self._obs(), float(term), term, trunc, {"success": term}

    def set_grasp(self, mode: str, aperture: float, force: str) -> dict[str, Any]:
        """Run the synergy grasp at the current wrist pose until settled."""
        if mode not in GRASP_MODES:
            raise ValueError(f"mode must be one of {list(GRASP_MODES)}")
        if force not in FORCE_LEVELS:
            raise ValueError(f"force must be one of {list(FORCE_LEVELS)}")
        aperture = float(aperture)
        if not 0.0 <= aperture <= 1.0:
            raise ValueError("aperture must be in [0, 1]")
        sim = self.sim
        # keep the TCP of the NEW mode where the old one was: a mode switch
        # must not shift the commanded grasp point
        p_w, R_w = self._wrist_pose()
        p_tcp = p_w + R_w @ np.asarray(TCP[sim.ctrl.mode])
        p_w_new = p_tcp - R_w @ np.asarray(TCP[mode])
        sim.d.mocap_pos[sim.mocap_id] = p_w_new
        sim.d.mocap_quat[sim.mocap_id] = _mat2quat_wxyz(R_w)
        t0 = sim.d.time
        r = sim.grasp(mode, aperture, force)
        self.control_steps += int(round((sim.d.time - t0) / CONTROL_DT))
        term, trunc = self._done_flags()
        self.last_grasp = {"contacts": list(r.contacts), "slip": bool(r.slip), "force_limit": bool(r.force_limit)}
        return {
            "receipt": {
                "grasp_mode": mode,
                "aperture": aperture,
                "force": force,
                "contacts": list(r.contacts),
                "force_limit": bool(r.force_limit),
                "slip": bool(r.slip),
                "settled": bool(r.settled),
                "time_s": round(float(r.time), 3),
            },
            "obs": self._obs(),
            "terminated": term,
            "truncated": trunc,
        }

    # -------------------------------------------------------- observation
    def _wrist_pose(self) -> tuple[np.ndarray, np.ndarray]:
        sim = self.sim
        return sim.d.xpos[sim.wrist_body].copy(), sim.d.xmat[sim.wrist_body].reshape(3, 3).copy()

    def eef_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """(TCP position, eef rotation matrix) in LIBERO conventions."""
        p_w, R_w = self._wrist_pose()
        return p_w + R_w @ np.asarray(TCP[self.sim.ctrl.mode]), R_w @ EEF_FLIP

    def finger_closure(self) -> dict[str, float]:
        """0 = fully open, 1 = fully closed, per finger (synergy coordinate)."""
        return {f: round(1.0 - float(self.sim.ctrl.fingers[f].s), 3) for f in FINGERS}

    def hand_state(self) -> dict[str, Any]:
        c = self.sim.ctrl
        return {
            "grasp_mode": c.mode,
            "aperture_command": round(float(c.target), 3),
            "force": c.force,
            "finger_closure": self.finger_closure(),
            "contacts": [f for f, v in self.sim.finger_contacts(targets_only=False).items() if v],
            "slip": bool(self.sim.slip()),
            "force_limit": bool(self.sim.at_force_limit()),
        }

    def raw_obs(self) -> dict[str, Any]:
        pos, R = self.eef_pose()
        closure = self.finger_closure()
        thumb = closure["thumb"]
        others = float(np.mean([closure[f] for f in ("index", "middle", "ring")]))
        return {
            "robot0_eef_pos": pos,
            "robot0_eef_quat": _quat_wxyz_to_xyzw(_mat2quat_wxyz(R)),
            # 2-vector kept for code that expects a gripper: [thumb, mean other fingers] closure
            "robot0_gripper_qpos": np.array([thumb, others]),
            "robot0_hand": self.hand_state(),
            "task_descriptions": self.inst.instruction,
        }

    def _obs(self) -> dict[str, Any]:
        pos, R = self.eef_pose()
        raw = self.raw_obs()
        states = np.concatenate([pos, _mat_to_rotvec(R), raw["robot0_gripper_qpos"]]).astype(np.float32)
        # LIBERO's per-step images are rotated 180 deg (Pi0 convention) = bottom-up, mirrored
        img = self.render_camera("agentview", STEP_IMAGE, STEP_IMAGE, depth=False)[:, ::-1]
        return {
            "main_images": np.ascontiguousarray(img),
            "wrist_images": None,
            "states": states,
            "task_descriptions": self.inst.instruction,
        }

    # ------------------------------------------------------------ cameras
    def _renderer(self, height: int, width: int) -> mujoco.Renderer:
        key = (int(height), int(width))
        r = self._renderers.get(key)
        if r is None:
            r = mujoco.Renderer(self.sim.m, height=key[0], width=key[1])
            self._renderers[key] = r
        return r

    def _close_renderers(self) -> None:
        for r in self._renderers.values():
            try:
                r.close()
            except Exception:
                pass
        self._renderers = {}

    def _near_far(self) -> tuple[float, float]:
        m = self.sim.m
        return float(m.vis.map.znear * m.stat.extent), float(m.vis.map.zfar * m.stat.extent)

    def render_camera(self, camera_name: str = "agentview", height: int = 512, width: int = 512,
                      depth: bool = False):
        """Bottom-up RGB (uint8 HxWx3); with depth=True also an OpenGL [0,1] depth buffer."""
        cam = CAMERA_MAP.get(camera_name, camera_name)
        r = self._renderer(height, width)
        mujoco.mj_forward(self.sim.m, self.sim.d)
        r.update_scene(self.sim.d, camera=cam)
        rgb = r.render()[::-1].copy()  # mujoco.Renderer is top-down; robosuite returns bottom-up
        if not depth:
            return rgb
        r.enable_depth_rendering()
        r.update_scene(self.sim.d, camera=cam)
        metric = r.render()[::-1].astype(np.float64)
        r.disable_depth_rendering()
        near, far = self._near_far()
        metric = np.clip(metric, near, far)
        buf = (1.0 - near / metric) / (1.0 - near / far)
        return rgb, np.clip(buf, 0.0, 1.0).astype(np.float32)[..., None]

    def get_camera_meta(self, camera_name: str = "agentview", height: int = 512, width: int = 512) -> dict:
        cam = CAMERA_MAP.get(camera_name, camera_name)
        m, d = self.sim.m, self.sim.d
        mujoco.mj_forward(m, d)
        cid = m.camera(cam).id
        f = 0.5 * height / np.tan(np.radians(m.cam_fovy[cid]) / 2.0)
        K = np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])
        T = np.eye(4)
        T[:3, :3] = d.cam_xmat[cid].reshape(3, 3) @ EEF_FLIP  # MuJoCo cam -> OpenCV optical frame
        T[:3, 3] = d.cam_xpos[cid]
        near, far = self._near_far()
        return {"camera_name": camera_name, "height": int(height), "width": int(width),
                "intrinsic_K": K, "extrinsic_cam2world": T, "depth_near": near, "depth_far": far}

    # ------------------------------------------------------------- status
    def get_task_language(self) -> str:
        return self.inst.instruction

    def check_success(self) -> bool:
        return bool(success(self.sim, self.inst))

    def success_report(self) -> dict[str, bool]:
        return success_report(self.sim, self.inst)

    def get_pad_contacts(self) -> dict[str, Any]:
        """Per-finger object contacts in LIBERO's pad-contact layout.

        "left" holds the thumb, "right" the other fingers; each entry's token
        names the finger. Table contacts are left out (as with LIBERO pads,
        the reading covers finger-object contact only).
        """
        sim = self.sim
        agg: dict[str, list] = {}
        f6 = np.zeros(6)
        for i in range(sim.d.ncon):
            c = sim.d.contact[i]
            for a, b in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                finger = sim.geom_finger.get(a)
                if finger is None or b in sim.hand_geoms or b in sim.static_geoms:
                    continue
                mujoco.mj_contactForce(sim.m, sim.d, i, f6)
                e = agg.setdefault(finger, [np.zeros(3), 0.0, 0])
                e[0] += c.pos
                e[1] += abs(float(f6[0]))
                e[2] += 1
        contacts: dict[str, list] = {"left": [], "right": []}
        for finger in FINGERS:
            if finger not in agg:
                continue
            xyz, force, n = agg[finger]
            side = "left" if finger == "thumb" else "right"
            contacts[side].append({"token": finger, "world_contact_xyz": (xyz / n).tolist(),
                                   "normal_force_n": round(force, 3)})
        return {"available": True, "schema_version": HAND_CONTACTS_SCHEMA, "contacts": contacts,
                "control_steps": int(self.control_steps)}

    def get_action_spec(self) -> dict:
        return {"default": {
            "shape": [7], "low": [-1.0] * 7, "high": [1.0] * 7,
            "description": ("Allegro floating wrist: [dx, dy, dz] x 0.05 m and world rotation vector "
                            "x 0.10 rad applied to the measured grasp-centre pose, then hand: -1 opens "
                            "the current grasp mode, +1 closes it, 0 holds."),
        }}

    def close(self) -> None:
        self._close_renderers()
