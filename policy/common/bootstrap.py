import os
import sys
from policy.common.paths import PROJECT, AUDIT

def setup():
    for folder in (PROJECT / 'environment/site-packages', PROJECT / 'simulation/core', PROJECT / 'runtime/k1'):
        value = str(folder)
        if value not in sys.path:
            sys.path.insert(0, value)
    os.environ.setdefault('O', str(AUDIT))
    os.environ.setdefault('HX4_STATION_VERSION', 'station_v2')
    os.environ.setdefault('HX4_TORCH_PATH', str(PROJECT / 'environment/site-packages'))
    os.environ.setdefault('PANEL', 'half_angle')
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    os.environ.setdefault('WORKERS', '4')
