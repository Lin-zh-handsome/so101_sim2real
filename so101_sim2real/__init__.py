"""SO-ARM101 environment; all policy-facing joints use radians."""
from gymnasium.envs.registration import register, registry
from .env import SO101PickPlaceEnv

if "SO101PickPlace-v0" not in registry:
    register(id="SO101PickPlace-v0", entry_point="so101_sim2real:SO101PickPlaceEnv")
__all__ = ["SO101PickPlaceEnv"]

from .usb_env import SO101USBInsertionEnv

if "SO101USBInsertion-v0" not in registry:
    register(id="SO101USBInsertion-v0", entry_point="so101_sim2real:SO101USBInsertionEnv")
__all__.append("SO101USBInsertionEnv")
