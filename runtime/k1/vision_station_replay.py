"""Independent open-loop replay. Never use the policy, IK, a snapshot or teacher states."""

import hashlib
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, wait

import numpy as np

from vision_fixed import FixedEnv, fixed_model
from vision_guard import Guard, atomic_json
from vision_station import ROOT, load

DEST = ROOT / "replay"


