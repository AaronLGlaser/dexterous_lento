"""MJCF scene builder: Allegro right hand on a floating wrist above a table.

The wrist is a free body welded (softly) to a mocap target. move_pose and
move_delta drive the mocap, and the weld behaves like an impedance-controlled
arm, so contact with the table stays compliant instead of penetrating. Hand
bodies are gravity-compensated so the weld only has to track motion.

World frame: z up, the table top is the plane z = 0, and the robot side is -x.
"""

from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ALLEGRO_DIR = REPO / "assets" / "wonik_allegro"  # vendored from MuJoCo Menagerie (BSD, see LICENSE)

# Rotation that takes the Menagerie palm frame into our wrist frame. In the
# wrist frame, +x = finger direction, -z = palm normal (palm faces down at
# identity), +y = toward the thumb side. Calibrated by scripts/calibrate_palm.py.
PALM_QUAT_IN_WRIST = "0.707107 0 0.707107 0"  # 90 deg about y

ACTUATOR_KP = 3.0  # N*m/rad; Menagerie default is 1.0, too weak to lift heavy objects
TORQUE_CAP = 0.7  # N*m absolute actuator clamp; set_grasp lowers it per force level


@dataclass
class ObjectSpec:
    name: str
    shape: str  # box | cylinder | sphere | capsule | ellipsoid
    size: tuple[float, ...]  # MuJoCo geom size convention (half-extents)
    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    mass: float = 0.1
    friction: float = 1.0
    rgba: tuple[float, float, float, float] = (0.8, 0.3, 0.2, 1.0)
    free: bool = True  # False -> static fixture (e.g. a bin wall)
    collide: bool = True  # False -> visual-only marker (e.g. a place target pad)


@dataclass
class SceneSpec:
    objects: list[ObjectSpec] = field(default_factory=list)
    wrist_pos: tuple[float, float, float] = (-0.15, 0.0, 0.25)
    table_half: tuple[float, float] = (0.4, 0.4)
    light_dir: tuple[float, float, float] = (0.2, 0.1, -1.0)  # randomized later


def _fmt(v) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


def _hand_tree() -> ET.Element:
    root = ET.parse(ALLEGRO_DIR / "right_hand.xml").getroot()
    root.find("compiler").set("meshdir", str((ALLEGRO_DIR / "assets").as_posix()))
    # stronger, torque-clamped position actuators
    for d in root.iter("default"):
        if d.get("class") == "allegro_right":
            pos = d.find("position")
            pos.set("kp", str(ACTUATOR_KP))
            pos.set("forcerange", f"{-TORQUE_CAP} {TORQUE_CAP}")
            # joint damping scaled with kp to keep the finger loop well damped
            d.find("joint").set("damping", "0.15")
    for b in root.find("worldbody").iter("body"):
        b.set("gravcomp", "1")
    return root


def build_xml(spec: SceneSpec) -> str:
    root = _hand_tree()
    root.set("model", "lento_dex")
    option = root.find("option")
    option.set("timestep", "0.002")  # 500 Hz control/sim rate
    option.set("noslip_iterations", "2")  # reduces creep in long static grasps

    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="640", offheight="640")  # RPent boundary images are 512x512
    ET.SubElement(visual, "quality", shadowsize="4096")

    asset = root.find("asset")
    ET.SubElement(asset, "texture", name="grid", type="2d", builtin="checker", width="512", height="512",
                  rgb1="0.55 0.5 0.45", rgb2="0.5 0.45 0.4")
    ET.SubElement(asset, "material", name="table", texture="grid", texrepeat="8 8", reflectance="0.05")
    ET.SubElement(asset, "texture", type="skybox", builtin="gradient", rgb1="0.6 0.7 0.8", rgb2="0.1 0.1 0.15",
                  width="256", height="1536")

    world = root.find("worldbody")
    palm = world.find("body[@name='palm']")
    world.remove(palm)

    ET.SubElement(world, "light", name="key", pos="0 0 1.5", dir=_fmt(spec.light_dir), directional="true",
                  castshadow="true")
    ET.SubElement(world, "light", name="fill", pos="-0.5 -0.5 1.0", dir="0.5 0.5 -1", diffuse="0.3 0.3 0.3",
                  castshadow="false")
    tx, ty = spec.table_half
    ET.SubElement(world, "geom", name="table", type="box", size=f"{tx} {ty} 0.02", pos="0 0 -0.02",
                  material="table", friction="0.8 0.005 0.0001")

    # floating wrist + mocap target
    wrist = ET.SubElement(world, "body", name="wrist", pos=_fmt(spec.wrist_pos), gravcomp="1")
    ET.SubElement(wrist, "freejoint", name="wrist_free")
    ET.SubElement(wrist, "inertial", pos="0 0 0", mass="1.0", diaginertia="0.005 0.005 0.005")
    ET.SubElement(wrist, "site", name="wrist_site", size="0.005", rgba="1 0 0 0.5", group="4")
    ET.SubElement(wrist, "camera", name="wrist_cam", pos="-0.06 0 0.06", xyaxes="0 -1 0 0.6 0 0.8", fovy="75")
    palm.set("quat", PALM_QUAT_IN_WRIST)
    palm.set("pos", "0 0 0")
    wrist.append(palm)
    ET.SubElement(world, "body", name="wrist_target", mocap="true", pos=_fmt(spec.wrist_pos))

    ET.SubElement(world, "camera", name="overhead", pos="0.55 0 0.65", xyaxes="0 1 0 -0.75 0 0.66", fovy="55")
    ET.SubElement(world, "camera", name="side", pos="0.1 -0.6 0.3", xyaxes="1 0 0 0 0.4 0.92", fovy="55")

    for o in spec.objects:
        body = ET.SubElement(world, "body", name=o.name, pos=_fmt(o.pos), quat=_fmt(o.quat))
        if o.free:
            ET.SubElement(body, "freejoint", name=f"{o.name}_free")
        geom = ET.SubElement(body, "geom", name=f"{o.name}_geom", type=o.shape, size=_fmt(o.size),
                             rgba=_fmt(o.rgba), mass=str(o.mass), friction=f"{o.friction} 0.01 0.0005", condim="4",
                             priority="1", solref="0.004 1", solimp="0.95 0.99 0.001")
        if not o.collide:
            geom.set("contype", "0")
            geom.set("conaffinity", "0")

    equality = ET.SubElement(root, "equality")
    # stiff but compliant 6-DoF "arm"
    ET.SubElement(equality, "weld", name="wrist_weld", body1="wrist", body2="wrist_target", solref="0.02 1")
    return ET.tostring(root, encoding="unicode")


def load(spec: SceneSpec):
    import mujoco

    model = mujoco.MjModel.from_xml_string(build_xml(spec))
    return model, mujoco.MjData(model)
