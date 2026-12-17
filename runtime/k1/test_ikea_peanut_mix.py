from policy.common.paths import K1, SHOWROOM, RUNTIME_ASSETS
#!/usr/bin/env python3
"""Run a fixed-base HX4 peanut pouch opening and dispensing trial in MuJoCo."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from hx4_tactile import HX4Tactile, add_tactile_sensors


DEFAULT_SCENE = SHOWROOM
ARMS = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow',
        'wrist_roll', 'wrist_pitch', 'wrist_yaw')
TABLE = 0.75016815
BAG = np.array([0.255, -0.780, TABLE + 0.001])
CUP = np.array([0.255, -0.899, TABLE + 0.001])
SOURCE_POUCH = 'ikea_shelf_peanut_mix_bag_0'
MOUTH = np.array([0., 0., 0.160])
LEFT_GRIP = np.array([-.003, -.056, .114])
RIGHT_GRIP = np.array([-.006, .059, .177])
PINCH = np.array([-.759, 1.058, -.545, -.027, 1.224, .747, 0, .85, .85, 0, .85, .85])
SQUEEZE = np.array([-1.287, .911, -.126, -.034, 1.293, .743])
MIRROR = np.array([-1, -1, -1, -1, 1, 1, -1, 1, 1, -1, 1, 1])
PARTICLES = 24
PARTICLE_MASS = 0.001
SEAL_LOAD = 1.2
POUR_ANGLE = 113
POUR_HOLD = 3.3
LIP_OFFSET = np.array([0., .005, .138])
FPS = 24


def xyz(values):
    return ' '.join(f'{value:.9g}' for value in values)


def box(parent, name, pos, half_size, **attributes):
    ET.SubElement(parent, 'geom', name=name, type='box', pos=xyz(pos),
                  size=xyz(half_size), **attributes)


def free_body(world, name, pos):
    body = ET.SubElement(world, 'body', name=name, pos=xyz(pos))
    ET.SubElement(body, 'freejoint', name=f'{name}_free')
    return body


def fixed_showroom(source):
    scene = ET.parse(source).getroot()
    include = scene.find('include')
    robot = ET.parse(source.parent / include.get('file')).getroot()
    from simulation.resources import absolute_asset_files
    absolute_asset_files(scene, source.parent)
    absolute_asset_files(robot, source.parent)
    pelvis = robot.find("./worldbody/body[@name='pelvis']")
    pelvis.remove(pelvis.find('freejoint'))
    robot.find('option').set('timestep', '.002')
    actuator = robot.find('actuator')
    for old in list(actuator):
        joint = old.get('joint')
        if joint.startswith('finger_'):
            kp, kv, force = 3, .055, 1
        elif 'wrist_' in joint:
            kp, kv, force = 85, 3, 18
        else:
            kp, kv, force = 240, 9, 47
        replacement = ET.Element('position', name=joint, joint=joint, kp=str(kp), kv=str(kv),
                                 forcelimited='true', forcerange=f'-{force} {force}')
        actuator.remove(old)
        actuator.append(replacement)

    world = scene.find('worldbody')
    for name in ('gantry', 'ikea_box'):
        world.remove(world.find(f"body[@name='{name}']"))
    equality = scene.find('equality')
    equality.remove(equality.find("weld[@name='gantry_weld']"))
    add_tactile_sensors(robot)
    return scene, robot


