"""Run all actual P1 acceptance tests and retain machine-readable records."""
import os
from _rendering import configure_rendering
configure_rendering()
from pathlib import Path
import json,subprocess,sys,datetime
from importlib.metadata import version
root=Path(__file__).resolve().parents[1]
out=root/"artifacts"/"acceptance"
out.mkdir(parents=True,exist_ok=True)
start=datetime.datetime.now(datetime.timezone.utc)
print("Starting actual MuJoCo P1 acceptance, one EGL device; no training.",flush=True)
with (out/"pytest.log").open("w") as stream:
    process=subprocess.run([sys.executable,"-m","pytest","-v","--junitxml="+str(out/"junit.xml")],
                           cwd=root,stdout=stream,stderr=subprocess.STDOUT)
summary={"started_utc":start.isoformat(),"ended_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
         "returncode":process.returncode,"python":sys.version,
         "packages":{n:version(n) for n in ["mujoco","gymnasium","numpy","scipy","Pillow","pytest"]}}
(out/"run_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
print((out/"pytest.log").read_text(),flush=True)
raise SystemExit(process.returncode)
