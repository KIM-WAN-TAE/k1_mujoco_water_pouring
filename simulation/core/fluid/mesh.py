"""Paper-cup dimensions used by the current reduced-order water model."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class PaperCup:
    """Interior dimensions in metres, measured from the supporting plane."""

    height: float
    floor_height: float
    floor_radius: float
    rim_radius: float

    def __post_init__(self):
        values = (self.height, self.floor_height, self.floor_radius, self.rim_radius)
        if (not np.isfinite(values).all() or not 0 < self.floor_height < self.height
                or not 0 < self.floor_radius <= self.rim_radius):
            raise ValueError('Invalid paper cup interior dimensions.')

    def radius_at(self, z):
        return np.interp(z, [self.floor_height, self.height], [self.floor_radius, self.rim_radius])
