"""Explicit placeholder for measured LeRobot-to-MJCF joint calibration."""
from dataclasses import dataclass
import numpy as np
from .config import JOINT_NAMES

@dataclass
class LeRobotCalibration:
    # sim_radians = real_units * scale + offset
    # These MUST come from the actual follower's calibration; no guessed zeroes.
    scale: np.ndarray
    offset: np.ndarray
    real_units: tuple[str, ...]
    joint_names: tuple[str, ...] = JOINT_NAMES

    def __post_init__(self):
        self.scale=np.asarray(self.scale,dtype=float)
        self.offset=np.asarray(self.offset,dtype=float)
        if (self.scale.shape != (6,) or self.offset.shape != (6,) or
            not np.isfinite(self.scale).all() or not np.isfinite(self.offset).all() or
            np.any(self.scale == 0) or len(self.real_units) != 6 or self.joint_names != JOINT_NAMES):
            raise ValueError("Provide six measured calibration scales, offsets and unit labels in JOINT_NAMES order")

    def to_sim(self, real_position):
        return np.asarray(real_position,dtype=float)*self.scale+self.offset

    def to_real(self, sim_radians):
        return (np.asarray(sim_radians,dtype=float)-self.offset)/self.scale
