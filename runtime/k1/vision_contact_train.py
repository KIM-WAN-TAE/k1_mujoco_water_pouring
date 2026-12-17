"""Four bounded worker pools share the same closed-loop policy and train-only states."""

import pickle
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack

import numpy as np

import vision_contact_policy as policy
import vision_contact_run as run
import vision_linked as link
from vision_contact_calibrate import calibrate
from vision_contact_gate import OUT
from vision_paced_train import panel
from vision_station import Guard, atomic_json, load, par, torch

exp = link.exp
SIZES = {"full": 12, "align": 12, "turn": 6, "recover": 6}
TAGS = {"full": "FULL", "align": "ALIGN", "turn": "TURN", "recover": "RETRY"}
STARTS = ("align", "turn", "recover")
SEED = 1849216


