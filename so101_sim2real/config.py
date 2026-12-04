from copy import deepcopy
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")

def load_config(path=None, overrides=None):
    with open(path or ROOT / "configs/p1.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg = deepcopy(cfg)
    for section, values in (overrides or {}).items():
        cfg.setdefault(section, {}).update(values)
    ratio = 1.0 / cfg["physics"]["control_hz"] / cfg["physics"]["timestep"]
    if abs(ratio - round(ratio)) > 1e-9:
        raise ValueError("Control period must contain an integer number of physics steps")
    if cfg["image"]["width"] < 1 or cfg["image"]["height"] < 1:
        raise ValueError("Image dimensions must be positive")
    return cfg
