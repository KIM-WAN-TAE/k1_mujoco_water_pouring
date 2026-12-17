"""Development feedback for the next PPO cycle and independent promotion evidence."""

from collections import defaultdict
from math import comb

import numpy as np

HANDS = ("left", "right")
MODES = ("finger", "wrist", "off")


