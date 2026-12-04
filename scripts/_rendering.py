"""Select a single idle EGL device; fall back to CPU without disturbing other work."""
import os
import subprocess

def configure_rendering():
    if os.environ.get("MUJOCO_GL") in ("osmesa","glfw"):
        return
    os.environ.setdefault("MUJOCO_GL","egl")
    if "MUJOCO_EGL_DEVICE_ID" in os.environ:
        return
    try:
        result=subprocess.run(
            ["nvidia-smi","--query-gpu=index,memory.used,utilization.gpu","--format=csv,noheader,nounits"],
            capture_output=True,text=True,timeout=10,check=True)
        devices=[]
        for line in result.stdout.strip().splitlines():
            index,memory,utilization=[int(x.strip()) for x in line.split(",")]
            if memory<512 and utilization<15:
                devices.append((memory,utilization,index))
        if devices:
            os.environ["MUJOCO_EGL_DEVICE_ID"]=str(min(devices)[2])
        else:
            os.environ["MUJOCO_GL"]="osmesa"
    except (OSError,ValueError,subprocess.SubprocessError):
        os.environ["MUJOCO_GL"]="osmesa"
    print("Renderer:",os.environ["MUJOCO_GL"],"device:",os.environ.get("MUJOCO_EGL_DEVICE_ID","CPU"),flush=True)
