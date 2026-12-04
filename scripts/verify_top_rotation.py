"""Check the requested optical-axis roll using actual before/after RGB renders."""
from _rendering import configure_rendering
configure_rendering()
from pathlib import Path
import json
import numpy as np
from PIL import Image
from so101_sim2real import SO101PickPlaceEnv
from so101_sim2real.config import ROOT

out=ROOT/"artifacts/p2/camera_rotation_check"
out.mkdir(parents=True,exist_ok=True)
before_env=SO101PickPlaceEnv(overrides={"camera":{"top_quat":[1.,0.,0.,0.]}})
try:
    before,_=before_env.reset(seed=123)
    before_cube=before_env.diagnostics()["cube_pose"]
finally:before_env.close()
after_env=SO101PickPlaceEnv()
try:
    after,_=after_env.reset(seed=123)
    after_cube=after_env.diagnostics()["cube_pose"]
    actual_quat=after_env.model.cam_quat[after_env.model.camera("top_cam").id].tolist()
finally:after_env.close()
clockwise=np.rot90(before["top_rgb"],k=-1)
counterclockwise=np.rot90(before["top_rgb"],k=1)
cw_mae=float(np.abs(after["top_rgb"].astype(float)-clockwise).mean())
ccw_mae=float(np.abs(after["top_rgb"].astype(float)-counterclockwise).mean())
record={"seed":123,"image_rotation":"clockwise_90_degrees","camera_quaternion_wxyz":actual_quat,
        "clockwise_pixel_mae":cw_mae,"counterclockwise_pixel_mae":ccw_mae,
        "wrist_rgb_identical":bool(np.array_equal(before["wrist_rgb"],after["wrist_rgb"])),
        "robot_state_identical":bool(np.array_equal(before["robot_state"],after["robot_state"])),
        "cube_pose_identical":bool(np.array_equal(before_cube,after_cube))}
assert cw_mae<.5 and cw_mae<ccw_mae*.1,record
assert record["wrist_rgb_identical"] and record["robot_state_identical"] and record["cube_pose_identical"]
Image.fromarray(before["top_rgb"]).save(out/"top_before.png")
Image.fromarray(after["top_rgb"]).save(out/"top_clockwise90.png")
Image.fromarray(np.concatenate([before["top_rgb"],after["top_rgb"]],axis=1)).save(out/"comparison_before_after.png")
(out/"verification.json").write_text(json.dumps(record,indent=2)+"\n")
print(json.dumps(record),flush=True)
