"""Read-only diagnostics. Keep train and held layouts separate and count paired trials once."""

import numpy as np

from vision_guard import atomic_json
from vision_paced_status import ROOT, read

OUT = ROOT / "contact_v2"


def confusion(pred, y):
    return {
        k: int(x.sum())
        for k, x in [
            ("tp", pred & y),
            ("fp", pred & ~y),
            ("tn", ~pred & ~y),
            ("fn", ~pred & y),
        ]
    }


