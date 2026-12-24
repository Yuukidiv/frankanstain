"""MuJoCo FR3 with a simple parallel gripper. All distances in metres.

The original Menagerie files stay untouched. The hand is an approximation,
not an identified model of a particular laboratory end effector.
"""
from __future__ import annotations

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .kinematics import FLANGE_Z, HOME, TCP_YAW, TCP_Z


def _section(parent: ET.Element, tag: str) -> ET.Element:
    child = parent.find(tag)
    return child if child is not None else ET.SubElement(parent, tag)


def _add_hand(root: ET.Element, wrist: ET.Element) -> None:
    # Mount to frame 7 directly. Some releases also contain an attachment
    # site or a fixed link8, so the flange offset must be applied only once.
    half = TCP_YAW / 2
    hand = ET.SubElement(
        wrist, "body", name="gripper", childclass="main", pos=f"0 0 {FLANGE_Z}",
        quat=f"{np.cos(half)} 0 0 {np.sin(half)}",
    )
    dark = ".08 .12 .17 1"
    white = ".82 .88 .95 1"
    aqua = ".11 .95 .85 1"
    ET.SubElement(hand, "geom", type="cylinder", size=".039 .009",
                  pos="0 0 .009", rgba=dark, mass=".15")
    ET.SubElement(hand, "geom", type="box", size=".027 .066 .018",
                  pos="0 0 .036", rgba=white, mass=".53")
    ET.SubElement(hand, "geom", type="box", size=".023 .061 .002",
                  pos="0 0 .056", rgba=dark, mass=".05")
    ET.SubElement(hand, "site", name="tcp", type="sphere", size=".005",
                  pos=f"0 0 {TCP_Z}", rgba=aqua)
    for sign, name in ((1, "left_jaw"), (-1, "right_jaw")):
        finger = ET.SubElement(hand, "body", name=name, pos="0 0 .058")
        ET.SubElement(finger, "joint", name=name, type="slide", axis=f"0 {sign} 0",
                      limited="true", range="0 .04", armature=".01", damping="1")
        ET.SubElement(finger, "geom", type="box", size=".011 .006 .028",
                      pos=f"0 {sign * 0.009} .028", rgba=dark, mass=".045")
        # A pad's inner plane is at ±q_slide, so the tip gap is q_left + q_right.
        ET.SubElement(finger, "geom", name=f"{name}_pad", type="box", size=".01 .0015 .011",
                      pos=f"0 {sign * 0.0015} {TCP_Z - .058}", rgba=aqua,
                      mass=".005", friction="1.5 .005 .0001")
    # Opposing pads meet exactly at zero. Their travel limits define closure.
    ET.SubElement(_section(root, "contact"), "exclude", body1="left_jaw", body2="right_jaw")


def _scene_xml(path: Path) -> str:
    """Adapt the bare, single-arm Menagerie franka_fr3/fr3.xml in memory."""
    root = ET.parse(path).getroot()
    compiler = _section(root, "compiler")
    for key in ("meshdir", "texturedir"):
        folder = compiler.get(key, compiler.get("assetdir", "."))
        compiler.set(key, (path.parent / folder).resolve().as_posix())
    _section(root, "option").attrib.update(integrator="implicitfast", timestep="0.002")
    visual = _section(root, "visual")
    _section(visual, "global").attrib.update(offwidth="1280", offheight="960")
    _section(visual, "headlight").attrib.update(ambient=".35 .35 .35", diffuse=".46 .46 .46")
    world = root.find("worldbody")
    if world is None:
        raise ValueError(f"{path} has no MJCF worldbody")
    joints = world.findall(".//joint")
    wrist = world.find(".//body[@name='fr3_link7']")
    if (wrist is None or len(joints) != 7 or joints[-1] not in wrist
            or any(j.get("type", "hinge") != "hinge" for j in joints)):
        raise ValueError(f"Expected a bare seven-joint franka_fr3 model in {path}")
    # The base is welded to the world, so MuJoCo's usual adjacent-body
    # filtering need not apply to the shoulder bearings at the base.
    if world.find(".//body[@name='fr3_link0']/body[@name='fr3_link1']") is not None:
        ET.SubElement(_section(root, "contact"), "exclude", body1="fr3_link0", body2="fr3_link1")
    _add_hand(root, wrist)
    for body in world.iter("body"):
        body.set("gravcomp", "1")
    ET.SubElement(world, "geom", name="table", type="plane", size="2 2 .05",
                  rgba=".115 .17 .23 1", pos="0 0 0")
    ET.SubElement(world, "light", pos=".6 -.6 1.7", dir="-.25 .3 -1",
                  diffuse=".62 .6 .56", specular=".18 .18 .18", castshadow="true")

    # Menagerie's keyframes have seven qpos/ctrl entries. Our nine joint
    # coordinates are initialized by reset() instead, including both slides.
    for block in root.findall("keyframe") + root.findall("actuator"):
        root.remove(block)
    actuators = ET.SubElement(root, "actuator")
    kp = (3600, 3600, 3000, 2600, 1600, 1500, 1200, 1800, 1800)
    kv = (210, 230, 150, 135, 45, 45, 30, 22, 22)
    force = (87, 87, 87, 87, 12, 12, 12, 30, 30)
    for joint, k, d, f in zip(world.iter("joint"), kp, kv, force, strict=True):
        name = joint.attrib["name"]
        ET.SubElement(actuators, "position", name=f"{name}_servo", joint=name,
                      kp=str(k), kv=str(d), forcelimited="true", forcerange=f"{-f} {f}")
    return ET.tostring(root, encoding="unicode")


class Physics:
    """Position-servo dynamics with a separate scratch state for IK and contact tests."""

    def __init__(self, model_path: str):
        import mujoco

        self._mj = mujoco
        self.model = mujoco.MjModel.from_xml_string(_scene_xml(Path(model_path)))
        self.data = mujoco.MjData(self.model)
        self._preview = mujoco.MjData(self.model)
        self._tcp = self.model.site("tcp").id
        self.home = HOME.copy()
        self.limits = self.model.jnt_range[:7].copy()
        self.reset()

    @property
    def q(self) -> np.ndarray:
        return self.data.qpos[:7].copy()

    @property
    def width(self) -> float:
        return float(np.clip(self.data.qpos[7:9].sum(), 0, .08))

    def _pose(self, data) -> tuple[np.ndarray, np.ndarray]:
        return data.site_xpos[self._tcp].copy(), data.site_xmat[self._tcp].reshape(3, 3).copy()

    def pose(self) -> tuple[np.ndarray, np.ndarray]:
        return self._pose(self.data)

    def evaluate(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ideal tool pose and world-frame [linear, angular] Jacobian."""
        state = self._preview
        state.qpos[:7] = q
        self._mj.mj_fwdPosition(self.model, state)
        jac = np.empty((6, self.model.nv))
        self._mj.mj_jacSite(self.model, state, jac[:3], jac[3:], self._tcp)
        position, rotation = self._pose(state)
        return position, rotation, jac[:, :7].copy()

    def _in_range(self, q: np.ndarray, width: float) -> bool:
        return bool(q.shape == (7,) and 0 <= width <= .08
                    and np.all(q >= self.limits[:, 0]) and np.all(q <= self.limits[:, 1]))

    def collision(self, q: np.ndarray, width: float) -> bool:
        """Reject invalid commands and actual penetrations, leaving live state intact."""
        q = np.asarray(q)
        if not self._in_range(q, width):
            return True
        state = self._preview
        state.qpos[:7] = q
        state.qpos[7:9] = width / 2
        self._mj.mj_fwdPosition(self.model, state)
        return any(contact.dist < -1e-6 for contact in state.contact)

    def reset(self) -> None:
        self._mj.mj_resetData(self.model, self.data)
        self.data.qpos[:7] = self.home
        self.data.qpos[7:9] = .04
        self.hold()

    def hold(self) -> None:
        """Brake the simulation immediately and discard any unstepped time."""
        self._remainder = 0.0
        self.data.qvel[:] = 0.0
        self.data.qacc_warmstart[:] = 0.0
        self.data.ctrl[:] = self.data.qpos
        self._mj.mj_forward(self.model, self.data)

    def advance(self, q_command: np.ndarray, width_command: float, dt: float) -> None:
        """Step the servos on a fixed clock, carrying fractional time across calls."""
        q = np.asarray(q_command)
        if not self._in_range(q, width_command) or not np.isfinite(dt) or dt < 0:
            self.hold()
            raise ValueError("Invalid joint, aperture or timestep request")
        self.data.ctrl[:7] = q
        self.data.ctrl[7:9] = width_command / 2
        period = self.model.opt.timestep
        elapsed = self._remainder + dt
        steps = int(elapsed / period + 1e-10)
        self._remainder = elapsed - steps * period
        if steps:
            self._mj.mj_step(self.model, self.data, nstep=steps)
            # mj_step leaves derived transforms at the beginning of its final step.
            self._mj.mj_forward(self.model, self.data)
