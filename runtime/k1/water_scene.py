from policy.common.paths import K1, SHOWROOM, RUNTIME_ASSETS
"""Fixed K1 HX4, IKEA table, Montbest 330 mL MJCF and the VOF paper cup."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

ROOT = K1
DAPG = Path(__file__).resolve().parents[2] / "simulation/core"
sys.path.insert(0, str(DAPG))
from scene import DEFAULT_SCENE, TABLE, cylinder, fixed_showroom, xyz
from physical.pet import wall_ring
from physical.assets.montbest_330.cap_release import update_cap_release as update_cap_release
from fluid.mesh import PaperCup

PET = DAPG / "physical/assets/montbest_330"
PROPS = json.loads((PET / "properties.json").read_text())
PAPER = ROOT / "assets/water"
CUP = PaperCup(**json.loads((PAPER / "cup.json").read_text()))
MOUTH = PROPS["mouth_center_asset_m"][2]
CAP = PROPS["cap_base_m"]
TURN = 2 * np.pi * PROPS["release_turns"]
PITCH = PROPS["thread_pitch_m"]
TABLE_NAME = "ikea_central_dining_set_collision_0"
CENTER = -0.61784863


HEAD = "head_realsense_rgb"
PITCH_DOWN = np.deg2rad(28.0)
REFERENCE = json.loads((PAPER / "contact/sources.json").read_text())


def add_head(robot, pelvis):
    """Simulated positive pitch about the shaft inferred from the K1 head assembly."""
    head = pelvis.find(".//body[@name='head_link']")
    torso = pelvis.find("body[@name='torso_link']")
    robot.find("asset/mesh[@name='head_link']").set("file", str(PAPER / "head.stl"))
    ET.SubElement(
        robot.find("asset"),
        "mesh",
        name="fixed_neck",
        file=str(PAPER / "neck.stl"),
        scale=".001 .001 .001",
    )
    ET.SubElement(
        torso,
        "geom",
        name="neck_base",
        type="mesh",
        mesh="fixed_neck",
        pos=head.get("pos"),
        group="2",
        contype="0",
        conaffinity="0",
        rgba=".7 .7 .7 1",
        mass="0",
    )
    ET.SubElement(
        head,
        "joint",
        name="neck_pitch",
        type="hinge",
        axis="0 1 0",
        pos="-.003 0 .08675",
        range=xyz([0.0, PITCH_DOWN]),
        armature=".004",
        damping=".20",
    )
    ET.SubElement(
        robot.find("actuator"),
        "position",
        name="neck_pitch",
        joint="neck_pitch",
        kp="36",
        kv="1.1",
        forcerange="-2 2",
        ctrlrange=xyz([0.0, PITCH_DOWN]),
    )
    # Hide the inside of the housing for the on-board optical sensor only.
    head.find("geom[@name='head_link_visual_0']").set("group", "1")


def build(*, physical=None, surface_buffer=None, render_fill=False, fixed_waist=False):
    scene, robot = fixed_showroom(DEFAULT_SCENE)
    world, assets, eq = (scene.find(key) for key in ("worldbody", "asset", "equality"))
    for external in world.findall("camera"):
        world.remove(external)
    table = world.find(f"geom[@name='{TABLE_NAME}']")
    assert np.isclose(float(table.get("pos").split()[1]), CENTER)
    for geom in world.findall("geom"):
        if geom.get("name", "").startswith("ikea_target_line_"):
            world.remove(geom)
    pelvis = robot.find("./worldbody/body[@name='pelvis']")
    pelvis.set("pos", xyz((0.6, CENTER, 0.797)))
    add_head(robot, pelvis)
    if fixed_waist:
        torso = pelvis.find("body[@name='torso_link']")
        waist = torso.find("joint[@name='waist_yaw_joint']")
        motors = robot.find("actuator")
        motors.remove(motors.find("*[@joint='waist_yaw_joint']"))
        torso.remove(waist)
    # Fix both legs in the standing pose. Keep the URDF geometry and inertias.
    for side in ("left", "right"):
        leg = pelvis.find(f"body[@name='{side}_hip_pitch_link']")
        for body in leg.iter("body"):
            for joint in body.findall("joint"):
                actuator = robot.find("actuator")
                actuator.remove(actuator.find(f"position[@joint='{joint.get('name')}']"))
                body.remove(joint)
    for geom in pelvis.iter("geom"):
        if geom.get("group") == "3":
            # Left finger contacts drive the grasp gate. Right turns use a pinch proxy.
            geom.attrib.update(
                contype="4" if geom.get("name", "").startswith("finger_l_") else "8", conaffinity="1"
            )
    robot.find("option").attrib.update(timestep=".001", iterations="24", tolerance="1e-7")
    pet = ET.parse(PET / "montbest_330.xml").getroot()
    for asset in pet.find("asset"):
        if "file" in asset.attrib:
            asset.set("file", str(PET / asset.get("file")))
        assets.append(asset)
    for body in pet.findall("worldbody/body"):
        name = body.get("name")
        z = TABLE + 0.001 + (CAP if name == "bottle_cap" else 0)
        pos = xyz((0.253, CENTER, z))
        body.set("pos", pos)
        world.append(body)
        ET.SubElement(world, "body", name=name + "_anchor", mocap="true", pos=pos)
        ET.SubElement(
            eq,
            "weld",
            name=name + "_hold",
            body1=name + "_anchor",
            body2=name,
            active="false",
            relpose="0 0 0 1 0 0 0",
            solref=".004 1",
            solimp=".997 .999 .001",
            torquescale=".35",
        )
    # Keep the screw pitch, seal travel and release thresholds from the original asset.
    # Approximate the carried water by a fixed 215 g payload at mid-fill.
    bottle = world.find("body[@name='water_bottle']")
    bottle.find("geom[@name='bottle_grip_hull']").attrib.update(solref=".007 1", solimp=".95 .99 .001")
    payload = ET.SubElement(bottle, "body", name="water_payload", pos="0 0 .05")
    ET.SubElement(payload, "inertial", pos="0 0 0", mass=".215", diaginertia=".000216 .000216 .000092")
    world.find(".//joint[@name='cap_yaw']").set("armature", ".00005")
    world.find(".//geom[@name='lid_contact']").set("conaffinity", "1")
    for constraint in pet.find("equality"):
        eq.append(constraint)
    ET.SubElement(
        assets, "mesh", name="cup_surface", file=str(PAPER / "paper_cup.obj"), inertia="shell"
    )
    cup = ET.SubElement(
        world, "body", name="paper_cup", pos=xyz((0.25, CENTER - 0.14, TABLE)), mocap="true"
    )
    ET.SubElement(
        cup,
        "geom",
        name="white_paper",
        mesh="cup_surface",
        type="mesh",
        rgba=".98 .97 .94 1",
        group="2",
        contype="0",
        conaffinity="0",
    )
    wall = dict(rgba="0 0 0 0", group="3", contype="1", conaffinity="46")
    cylinder(
        cup, "cup_floor", (0, 0, CUP.floor_height / 2), (CUP.floor_radius, CUP.floor_height / 2), **wall
    )
    wall_ring(
        cup,
        "paper_wall",
        CUP.floor_height,
        CUP.height,
        CUP.floor_radius,
        CUP.rim_radius,
        segments=32,
        **wall,
    )
    # A visual-only mesh buffer is replaced with the current VOF surface in the renderer.
    ET.SubElement(
        assets,
        "mesh",
        name="surface_buffer",
        file=str(surface_buffer or PAPER / "contact/buffer.obj"),
        inertia="shell",
    )
    ET.SubElement(
        cup,
        "geom",
        name="water_surface",
        type="mesh",
        mesh="surface_buffer",
        contype="0",
        conaffinity="0",
        group="2",
        rgba="0 0 0 0",
        mass="0",
    )
    ET.SubElement(scene.find("visual"), "map", znear=".001")
    if physical is not None:
        from water_physics import physical_scene

        if physical.get("threads", True):
            assets.find("mesh[@name='bottle_cap']").set("file", str(PAPER / "threaded_cap.obj"))

        physical_scene(robot, world, eq, assets=assets, cap_path=PET / "bottle_cap.obj", **physical)
    with TemporaryDirectory() as temp:
        directory = Path(temp)
        if render_fill:
            from water_bottle_fill import add_buffers
            add_buffers(directory,assets,bottle)
        scene.find("include").set("file", "robot.xml")
        ET.ElementTree(robot).write(directory / "robot.xml")
        ET.ElementTree(scene).write(directory / "scene.xml")
        return mj.MjModel.from_xml_path(str(directory / "scene.xml"))
