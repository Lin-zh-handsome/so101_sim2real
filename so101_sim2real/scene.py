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
    lighting=cfg.get("lighting",{})
    # Fixed white housing; retain the original black STS3215 motor materials.
    for material in root.findall("./asset/material"):
        if not material.get("name", "").startswith("sts3215_"):
            material.set("rgba", "0.95 0.95 0.95 1")
        if lighting.get("matte_materials",False):
            material.set("specular","0")
            material.set("shininess","0")
            material.set("reflectance","0")
        elif "material_specular" in lighting:
            motor=material.get("name", "").startswith("sts3215_")
            material.set("specular",str(lighting.get("motor_specular",lighting["material_specular"]) if motor else lighting["material_specular"]))
            material.set("shininess",str(lighting.get("motor_shininess",lighting.get("material_shininess",.25)) if motor else lighting.get("material_shininess",.25)))
            material.set("reflectance","0")
    root.find("compiler").set("meshdir", str(source.parent / "assets"))
    root.find("option").set("timestep", str(cfg["physics"]["timestep"]))
    visual = root.find("visual")
    ET.SubElement(visual, "global", offwidth=str(max(640, cfg["image"]["width"])),
                  offheight=str(max(480, cfg["image"]["height"])))
    headlight={"ambient":numbers(lighting.get("headlight_ambient",[.45,.45,.45])),
               "diffuse":numbers(lighting.get("headlight_diffuse",[.6,.6,.6]))}
    if "headlight_specular" in lighting:headlight["specular"]=numbers(lighting["headlight_specular"])
    ET.SubElement(visual,"headlight",**headlight)
    ET.SubElement(visual, "map", znear="0.001")
    world = root.find("worldbody")
    key_light={"name":"key_light","pos":"0.1 -0.2 1.1",
               "dir":numbers(lighting.get("key_direction",[0,0,-1])),
               "diffuse":numbers(lighting.get("key_diffuse",[.8,.8,.8]))}
    if "key_specular" in lighting:key_light["specular"]=numbers(lighting["key_specular"])
    if "key_directional" in lighting:key_light["directional"]=str(lighting["key_directional"]).lower()
    ET.SubElement(world,"light",**key_light)
    top = cfg["scene"]["table_top"]
    ET.SubElement(world, "geom", name="table", type="box", pos=numbers([0.15, 0, top-0.025]),
                  size="0.4 0.32 0.025", rgba="0.55 0.57 0.60 1", friction="0.8 0.005 0.0001")
    if lighting.get("matte_materials",False) or "table_specular" in lighting:
        matte=lighting.get("matte_materials",False)
        ET.SubElement(root.find("asset"),"material",name="table_surface",rgba="0.55 0.57 0.60 1",
                      specular=str(0 if matte else lighting["table_specular"]),
                      shininess=str(0 if matte else lighting.get("table_shininess",.25)),reflectance="0")
        table=world.find("geom[@name='table']")
        table.attrib.pop("rgba",None)
        table.set("material","table_surface")
    x,y = cfg["scene"]["target_xy"]
    ET.SubElement(world, "geom", name="target_zone", type="cylinder",
                  pos=numbers([x,y,top+0.00005]),
                  size=numbers([cfg["scene"]["target_radius"],0.00005]),
                  rgba="0.08 0.75 0.18 1", contype="0", conaffinity="0", group="1")
    cube = ET.SubElement(world, "body", name="cube", pos=numbers([0.21,-0.03,top+0.0125]))
    ET.SubElement(cube, "freejoint", name="cube_free")
    h=cfg["scene"]["cube_size"]/2
    ET.SubElement(cube, "geom", name="cube_geom", type="box", size=numbers([h,h,h]),
                  mass=str(cfg["scene"]["cube_mass"]), rgba=numbers(cfg["scene"].get("cube_rgba",[0.04,0.04,0.04,1])),
                  friction="1 0.005 0.0001", condim="6")
    ET.SubElement(world, "camera", name="top_cam", pos=numbers(cfg["camera"]["top_pos"]),
                  quat=numbers(cfg["camera"].get("top_quat",[1,0,0,0])), fovy=str(cfg["camera"]["top_fovy"]))
    # The wrist_cam and its physical mount are already part of the official model.
    return ET.tostring(root, encoding="unicode")
