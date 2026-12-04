"""Extend the upstream robot without changing actuator/contact parameters."""
import xml.etree.ElementTree as ET
from .config import ROOT

def numbers(values):
    return " ".join(str(x) for x in values)

def build_scene(cfg):
    source = ROOT / "vendor/robotstudio_so101/so101.xml"
    if not source.exists():
        raise FileNotFoundError("Run python scripts/fetch_model.py first")
    root = ET.parse(source).getroot()
    # Fixed white housing; retain the original black STS3215 motor materials.
    for material in root.findall("./asset/material"):
        if not material.get("name", "").startswith("sts3215_"):
            material.set("rgba", "0.95 0.95 0.95 1")
    root.find("compiler").set("meshdir", str(source.parent / "assets"))
    root.find("option").set("timestep", str(cfg["physics"]["timestep"]))
    visual = root.find("visual")
    ET.SubElement(visual, "global", offwidth=str(max(640, cfg["image"]["width"])),
                  offheight=str(max(480, cfg["image"]["height"])))
    ET.SubElement(visual, "headlight", ambient="0.45 0.45 0.45", diffuse="0.6 0.6 0.6")
    ET.SubElement(visual, "map", znear="0.001")
    world = root.find("worldbody")
    ET.SubElement(world, "light", name="key_light", pos="0.1 -0.2 1.1", dir="0 0 -1",
                  diffuse="0.8 0.8 0.8")
    top = cfg["scene"]["table_top"]
    ET.SubElement(world, "geom", name="table", type="box", pos=numbers([0.15, 0, top-0.025]),
                  size="0.4 0.32 0.025", rgba="0.55 0.57 0.60 1", friction="0.8 0.005 0.0001")
    x,y = cfg["scene"]["target_xy"]
    ET.SubElement(world, "geom", name="target_zone", type="cylinder",
                  pos=numbers([x,y,top+0.00005]),
                  size=numbers([cfg["scene"]["target_radius"],0.00005]),
                  rgba="0.08 0.75 0.18 1", contype="0", conaffinity="0", group="1")
    cube = ET.SubElement(world, "body", name="cube", pos=numbers([0.21,-0.03,top+0.0125]))
    ET.SubElement(cube, "freejoint", name="cube_free")
    h=cfg["scene"]["cube_size"]/2
    ET.SubElement(cube, "geom", name="cube_geom", type="box", size=numbers([h,h,h]),
                  mass=str(cfg["scene"]["cube_mass"]), rgba="0.04 0.04 0.04 1",
                  friction="1 0.005 0.0001", condim="6")
    ET.SubElement(world, "camera", name="top_cam", pos=numbers(cfg["camera"]["top_pos"]),
                  quat=numbers(cfg["camera"].get("top_quat",[1,0,0,0])), fovy=str(cfg["camera"]["top_fovy"]))
    # The wrist_cam and its physical mount are already part of the official model.
    return ET.tostring(root, encoding="unicode")
