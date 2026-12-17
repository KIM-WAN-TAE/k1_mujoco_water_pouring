"""Reference time in 10 ms units. Sensors and physics keep their original cadence."""

from dataclasses import dataclass
from itertools import pairwise

CLOSE = {"left": 2438, "right": 2760}


@dataclass
class Pace:
    windows: tuple
    conditional: tuple | None = None
    active: bool = False

    def consider(self, phase, error, pressure):
        """Latch once before the last approach. No object, contact-ID or seat labels."""
        if self.conditional is None or self.active:
            return
        start = self.conditional[0]
        if error is None or not start - 8 <= phase < start:
            return
        gap, rot = error
        # Slow down only near alignment, with both hands holding their objects.
        factor = max(float(gap @ gap) / 0.00012**2, float(rot @ rot) / 0.012**2)
        if min(pressure) > 0.05 and 0.56 < factor < 400:
            self.active = True

    @property
    def extra(self):
        return sum(delay for _, _, delay in self.windows)

    def at(self, tick, hold=0):
        # The pre-contact clock may pause between the approach and first turn.
        # Its offset is removed by Clock.phase, not by the trajectory itself.
        offset = 0
        for window in self.windows:
            if window == self.conditional and not self.active:
                continue
            start, end, delay = window
            span = end - start
            start += offset + hold
            if tick < start:
                break
            if tick < start + span + delay:
                q, r = divmod((tick - start) * span, span + delay)
                return start - offset + q, r / (span + delay)
            offset += delay
        return tick - offset, 0.0


def pacing(hand, variant):
    from vision_station import SEAT

    release = {"left": 767, "right": 749}[hand]
    seat, close = SEAT[hand], CLOSE[hand]
    # All delays are multiples of the four-tick observation period.
    windows = {
        "pour": [
            (release + 132, release + 268, 24),
            (release + 460, release + 596, 24),
        ],
        "align": [(seat - 96, seat - 16, 20)],
        "sense": [(seat - 32, seat - 8, 12)],
        "turn": [(seat + 8, seat + 88, 16)],
        "release": [(close - 8, close + 128, 24)],
    }
    schedule = tuple(w for k in variant.split("+") for w in windows[k])
    if any(a[1] > b[0] for a, b in pairwise(schedule)):
        raise ValueError("Motion windows must be ordered without overlap")
    return Pace(schedule, windows["sense"][0] if "sense" in variant else None)
