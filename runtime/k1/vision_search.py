from policy.common.paths import K1, SHOWROOM, RUNTIME_ASSETS
"""Generate reproducible, dispersed tabletop trials with the contact expert."""

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import water_search as search

RUNS = RUNTIME_ASSETS / "water_runs"
RUN_NAME = os.environ.get("HX4_VISION_RUN", "vision_baseline")
if Path(RUN_NAME).name != RUN_NAME or RUN_NAME in ("", ".", ".."):
    raise ValueError("Choose a directory name under water_runs")
ROOT = RUNS / RUN_NAME


