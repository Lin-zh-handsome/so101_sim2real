"""Visualize physically tested grasp points and the frozen task geometry."""
from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,Circle
import numpy as np
from so101_sim2real.config import ROOT,load_config

cfg=load_config()["scene"]
rows=json.loads((ROOT/"artifacts/acceptance/workspace_samples.json").read_text())
xy=np.array([r["cube_xy"] for r in rows])
error=np.array([r["physical_error_m"] for r in rows])*1000
fig,ax=plt.subplots(figsize=(7,5),constrained_layout=True)
sc=ax.scatter(xy[:,0],xy[:,1],c=error,cmap="viridis",vmin=0,s=40)
ax.add_patch(Rectangle((cfg["spawn_x"][0],cfg["spawn_y"][0]),
                      np.ptp(cfg["spawn_x"]),np.ptp(cfg["spawn_y"]),
                      fill=False,color="tab:red",label="Validated spawn rectangle"))
ax.add_patch(Circle(cfg["target_xy"],cfg["target_radius"],alpha=.3,color="green",label="Fixed target"))
ax.scatter([.0388],[0],marker="s",c="black",label="Shoulder base")
ax.set(xlabel="World x (m)",ylabel="World y (m)",title=f"P1 physical reachability: {len(rows)} random scenes")
ax.set_aspect("equal");ax.grid(alpha=.2);ax.legend(loc="upper left",fontsize=8)
fig.colorbar(sc,ax=ax,label="Physical grasp-site position error (mm)")
dest=ROOT/"artifacts/workspace.png"
fig.savefig(dest,dpi=180)
print(dest)
