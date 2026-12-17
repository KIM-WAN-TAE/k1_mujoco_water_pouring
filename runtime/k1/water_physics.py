"""Contact-only variant of the K1 scene. All object poses evolve in MuJoCo."""

import xml.etree.ElementTree as ET
import numpy as np


def physical_scene(
    robot,
    world,
    eq,
    *,
    assets,
    cap_path,
    grooves=True,
    threads=True,
    preload_um=6,
    thread_imp=0.30,
    grip_margin=0.00012,
    resistance=None,
    mu=0.65,
    cap_mu=None,
    right_contact=True,
    dt=0.0005,
    plastic=True,
    squeeze_um=20,
    face_um=25,
    plastic_mu=0.32,
):
    # Bits: 1 furniture, 2 bottle, 4/8 hands, 16 cup, 32 cap, 64 other robot.
    if resistance is None:
        resistance = 0.0 if plastic else 0.002
    if resistance < 0 or mu < 0 or dt <= 0 or plastic_mu < 0:
        raise ValueError("Invalid contact parameters")
    robot.find("option").attrib.update(
        timestep=str(dt), iterations="60", tolerance="1e-9", cone="elliptic", impratio="40"
    )
    for name in ("water_bottle", "bottle_cap"):
        world.remove(world.find(f"body[@name='{name}_anchor']"))
        eq.remove(eq.find(f"weld[@name='{name}_hold']"))

    def surface(g, bit, mask, friction):
        g.attrib.update(
            contype=str(bit),
            conaffinity=str(mask),
            condim="4",
            friction=f"{friction} {min(0.001, friction * 0.002)} .00005",
            solref=".004 1",
            solimp=".95 .995 .0005",
        )

    for g in robot.findall("worldbody//geom[@group='3']"):
        name = g.get("name", "")
        if name.startswith(("finger_l_", "hx4_d12_left")):
            surface(g, 4, 1 | 2 | 8 | 16 | 32, mu)
        elif name.startswith(("finger_r_", "hx4_d12_right")):
            surface(g, 8, 1 | 2 | 4 | 16 | (32 if right_contact else 0), mu)
        else:
            surface(g, 64, 1 | 2 | 16 | 32, 0.4)
        if name.startswith("finger_"):
            digit = (int(name.split("_")[2][4:]) - 1) // 3
            flag = 128 << digit
            g.set("contype", str(int(g.get("contype")) | flag))
            g.set("conaffinity", str(int(g.get("conaffinity")) | (1920 ^ flag)))
    for name, bit, mask in (
        ("bottle_grip_hull", 2, 1 | 4 | 8 | 16 | 64),
        ("lid_contact", 32, 1 | 4 | 16 | 64 | (8 if right_contact else 0)),
    ):
        surface(world.find(f".//geom[@name='{name}']"), bit, mask, mu)
    # Express the same pitch in radians per metre. This avoids combining the
    # raw inverse yaw inertia with a millimetre-scale axial solver residual.
    eq.find("joint[@name='screw_pitch']").attrib.update(
        joint1="cap_yaw", joint2="cap_lift", polycoef=f"0 {2 * np.pi / 0.003} 0 0 0"
    )
    lid = world.find(".//geom[@name='lid_contact']")
    if cap_mu is not None:
        if cap_mu < 0:
            raise ValueError("Negative cap friction")
        lid.set("friction", f"{cap_mu} {min(0.001, cap_mu * 0.002)} .00005")
    lid.attrib.update(
        mesh="bottle_cap", margin=".00022", solref=".002 1", solimp=".995 .9999 .00025", priority="2"
    )
    world.find(".//joint[@name='cap_yaw']").attrib.pop("armature")
    world.find(".//joint[@name='cap_yaw']").attrib.update(
        solreffriction=".001 1", solimpfriction=".999 .9999 .0001"
    )
    world.find(".//joint[@name='cap_yaw']").set("frictionloss", str(resistance))
    # Initial water load (280 mL at 20 C), cylindrical approximation at rest.
    mass = 0.280 * 0.9982
    r, h = 0.0292, 0.104
    side = mass * (3 * r * r + h * h) / 12
    payload = world.find(".//body[@name='water_payload']")
    payload.set("pos", "0 0 .062")
    payload.find("inertial").attrib.update(
        mass=str(mass), diaginertia=f"{side} {side} {mass * r * r / 2}"
    )
    cup = world.find("body[@name='paper_cup']")
    cup.attrib.pop("mocap")
    ET.SubElement(cup, "freejoint", name="paper_cup_free")
    ET.SubElement(cup, "inertial", pos="0 0 .03", mass=".005", diaginertia="4e-6 4e-6 4.5e-6")
    for geom in cup.findall("geom[@group='3']"):
        surface(geom, 16, 1 | 2 | 4 | 8 | 32 | 64, 0.45)

    # The asset's closed convex hulls overlap at the threaded neck. Pair a hollow
    # skirt and underside against a separate neck and shoulder, including after release.
    bottle = world.find("body[@name='water_bottle']")
    cap = world.find("body[@name='bottle_cap']")

    if grooves:
        from water_grooves import add_grip

        add_grip(assets, cap, lid, cap_path, grip_margin)

    def hidden(body, name, kind, pos, size, **kw):
        g = ET.SubElement(
            body,
            "geom",
            name=name,
            type=kind,
            pos=" ".join(map(str, pos)),
            size=" ".join(map(str, size)),
            mass="0",
            group="3",
            rgba="0 0 0 0",
            **kw,
        )
        surface(g, 2048 if body is bottle else 4096, 4096 if body is bottle else 2048, 0.3)

    hidden(bottle, "neck_shell", "cylinder", [0, 0, 0.1391], [0.0126, 0.0091])
    hidden(bottle, "shoulder_shell", "cylinder", [0, 0, 0.121], [0.019, 0.009])
    hidden(bottle, "body_shell", "cylinder", [0, 0, 0.056], [0.030, 0.056])
    hidden(cap, "lid_ceiling", "cylinder", [0, 0, 0.0112], [0.0146, 0.0012])
    for i, a in enumerate(np.arange(16) * np.pi / 8):
        hidden(
            cap,
            f"lid_skirt_{i}",
            "box",
            [0.0141 * np.cos(a), 0.0141 * np.sin(a), 0.0052],
            [0.0008, 0.00282, 0.0052],
            euler=f"0 0 {a}",
        )
    if plastic:
        from water_interface import add_interface

        add_interface(world, squeeze_um=squeeze_um, face_um=face_um, plastic_mu=plastic_mu)
        if threads:
            from water_threads import add_threads

            add_threads(assets, bottle, cap, plastic_mu, preload_um, thread_imp)
        for g in world.findall(".//geom"):
            if g.get("name", "").startswith("hdpe_"):
                g.set("priority", "1")
