"""Fixed-base K1 HX4 in the existing IKEA showroom."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from policy.common.paths import K1
# Simulator modules are supplied by policy.common.bootstrap.
from test_ikea_peanut_mix import DEFAULT_SCENE, TABLE, box, fixed_showroom, free_body, xyz

BOTTLE = np.array([.253, -.775, TABLE + .001])
CUP = np.array([.253, -.925, TABLE + .001])
NECK = .180
RIM = .090
CUP_RADIUS = .038
LEFT_GRIP = np.array([0., -.031, .109])
RIGHT_GRIP = np.array([0., .015, .006])


def cylinder(body, name, center, size, **attributes):
    return ET.SubElement(body, 'geom', type='cylinder', name=name, pos=xyz(center),
                         size=xyz(size), **attributes)


def camera(parent, name, origin, target, fovy):
    view = np.array(target) - origin
    right = np.cross(view, [0, 0, 1])
    right /= np.linalg.norm(right)
    up = np.cross(right, view)
    up /= np.linalg.norm(up)
    ET.SubElement(parent, 'camera', name=name, pos=xyz(origin), xyaxes=xyz([*right, *up]), fovy=str(fovy))


def load_model(source=DEFAULT_SCENE):
    scene, robot = fixed_showroom(source)
    robot.find('option').attrib.update(iterations='12', tolerance='1e-6')
    world, equality = scene.find('worldbody'), scene.find('equality')
    for marker in world.findall('geom'):
        if marker.get('name', '').startswith('ikea_target_line_'):
            marker.set('rgba', '0 0 0 0')
    pelvis = robot.find("./worldbody/body[@name='pelvis']")
    # Lightweight fingertip grasp proxies drive the assisted latches during training.
    # Keep the original showroom geometry and robot contact with the furniture.
    for geom in pelvis.iter('geom'):
        if geom.get('group') == '3':
            geom.set('contype', '4')
            geom.set('conaffinity', '1')

    pet = dict(rgba='.60 .79 .88 .52', mass='.055', contype='2', conaffinity='1', friction='.85 .01 .001')
    clear = dict(rgba='.69 .90 .94 .64', mass='0', contype='0', conaffinity='0')
    visual = dict(mass='0', contype='0', conaffinity='0')
    bottle = free_body(world, 'water_bottle', BOTTLE)
    cylinder(bottle, 'bottle_shell', (0, 0, .069), (.029, .068), **pet)
    cylinder(bottle, 'bottle_shoulder', (0, 0, .143), (.023, .012), **clear)
    cylinder(bottle, 'bottle_neck', (0, 0, .167), (.012, .022), **clear)
    for z in (.020, .028, .112, .120, .174):
        radius = .013 if z > .16 else .030
        cylinder(bottle, f'bottle_ridge_{z}', (0, 0, z), (radius, .001), **clear)
    cylinder(bottle, 'bottle_label', (0, 0, .073), (.0296, .025), rgba='.19 .57 .84 .85', **visual)
    cylinder(bottle, 'bottle_opening', (0, 0, .190), (.009, .0007), rgba='.11 .21 .26 1', **visual)

    cap = free_body(world, 'bottle_cap', BOTTLE + [0, 0, NECK])
    blue = dict(rgba='.04 .38 .83 1', mass='.009', contype='2', conaffinity='1', friction='.86 .01 .001')
    cylinder(cap, 'cap_shell', (0, 0, .007), (.016, .007), **blue)
    for i, angle in enumerate(np.linspace(0, 2*np.pi, 16, endpoint=False)):
        x, y = .016*np.array([np.cos(angle), np.sin(angle)])
        box(cap, f'cap_rib_{i}', (x, y, .007), (.00065, .001, .005),
            euler=xyz((0, 0, angle)), rgba='.13 .52 .93 1', **visual)

    cup = ET.SubElement(world, 'body', name='paper_cup', mocap='true', pos=xyz(CUP))
    paper = dict(rgba='.99 .96 .84 1', contype='1', conaffinity='3', friction='.8 .01 .001')
    cylinder(cup, 'cup_floor', (0, 0, .003), (.030, .003), **paper)
    for i, a in enumerate(np.linspace(0, 2*np.pi, 28, endpoint=False)):
        x, y = .0345*np.array([np.cos(a), np.sin(a)])
        box(cup, f'cup_wall_{i}', (x, y, .046), (.0012, .0044, .045),
            euler=xyz((0, .105, a)), **paper)
        box(cup, f'cup_rim_{i}', (.039*np.cos(a), .039*np.sin(a), RIM),
            (.0017, .0048, .0016), euler=xyz((0, 0, a)), rgba='1 .99 .93 1', **visual)

    for item, pos in (('water_bottle', BOTTLE), ('bottle_cap', BOTTLE+[0, 0, NECK])):
        anchor = f'{item}_anchor'
        ET.SubElement(world, 'body', name=anchor, mocap='true', pos=xyz(pos))
        ET.SubElement(equality, 'weld', name=f'{item}_hold', body1=anchor, body2=item,
                      active='true' if item == 'bottle_cap' else 'false',
                      relpose='0 0 0 1 0 0 0', solref='.008 1', torquescale='.28')
    camera(world, 'pour_side', (1.00, -1.54, 1.41), (.35, -.80, 1.05), 46)
    camera(world, 'pour_detail', (-.22, -.94, 1.20), (.255, -.81, .91), 41)

    with TemporaryDirectory(prefix='ikea-water-scene-') as temp:
        temp = Path(temp)
        scene.find('include').set('file', 'robot.xml')
        ET.ElementTree(robot).write(temp / 'robot.xml')
        ET.ElementTree(scene).write(temp / 'scene.xml')
        return mj.MjModel.from_xml_path(str(temp / 'scene.xml'))
