from policy.common.paths import K1, SHOWROOM, RUNTIME_ASSETS
"""Read only completed files and keep teacher, training and autonomous scores separate."""

import json
from pathlib import Path

ROOT = (
    RUNTIME_ASSETS
    / "water_runs/vision_baseline/continual/wide/tactile/station_v2/alignment_dapg/paced_pour_sense"
)


def read(file):
    return json.loads(file.read_text()) if file.exists() else {}


