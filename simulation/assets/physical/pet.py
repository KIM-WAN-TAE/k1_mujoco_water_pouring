"""Collision wall segments used by the current PET bottle and cup scene."""
import math
from scene import box, xyz

def wall_ring(body, name, z0, z1, r0, r1, *, segments=12, **attrs):
    tilt = math.atan2(r1-r0, z1-z0)
    half = math.hypot(z1-z0, r1-r0)/2
    radius = (r0+r1)/2 + .0015
    for i in range(segments):
        a = i*2*math.pi/segments
        sa, ca = math.sin(a/2), math.cos(a/2)
        sy, cy = math.sin(tilt/2), math.cos(tilt/2)
        box(body, f'{name}_{i}', (radius*math.cos(a), radius*math.sin(a), (z0+z1)/2),
            (.0017, radius*math.tan(math.pi/segments)+.0006, half+.0009),
            quat=xyz((ca*cy, -sa*sy, ca*sy, sa*cy)), **attrs)
