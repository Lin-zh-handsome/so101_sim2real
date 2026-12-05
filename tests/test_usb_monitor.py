"""Regression: a release during the first control cycle must be remembered."""
import numpy as np
import pytest
from so101_sim2real.usb_env import SO101USBInsertionEnv

@pytest.mark.parametrize("release",[False,True])
def test_first_cycle_grip_monitor(release):
    env=SO101USBInsertionEnv()
    try:
        env.reset(seed=99010,options={"randomize":False})
        action=env.data.ctrl[env.actuator_ids].copy()
        if release:action[-1]=env.action_space.high[-1]
        _,reward,terminated,truncated,info=env.step(action)
        assert info["monitored_physics_steps"]==50
        assert info["grasp_lost"]==release
        if release:
            assert 0<info["first_grasp_loss_time_s"]<=.05
            assert reward==0 and not terminated
        else:assert info["first_grasp_loss_time_s"] is None
    finally:env.close()
