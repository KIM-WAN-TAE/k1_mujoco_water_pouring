from policy.common.paths import K1, SHOWROOM, RUNTIME_ASSETS
"""Reach and contact screening. Coordinates are world metres."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import time,json,sys,traceback
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from water_contact import trial,build
from water_scene import CENTER,TABLE,MOUTH
ROOT=RUNTIME_ASSETS/'water_runs/dapg30'
REF=np.array([.24921429,-.6423462,.23783153,-.56697484])


