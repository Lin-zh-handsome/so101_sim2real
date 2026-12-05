"""USB-A assembly composed from unchanged mjfit insertion geometry."""
from copy import deepcopy
import xml.etree.ElementTree as ET
from .scene import build_scene, numbers
from .config import ROOT

def build_usb_scene(cfg):
    root = ET.fromstring(build_scene(cfg))
    world = root.find("worldbody")
    world.remove(world.find("body[@name='cube']"))
    world.remove(world.find("geom[@name='target_zone']"))
    wrist=root.find(".//camera[@name='wrist_cam']")
    camera=cfg.get("camera",{})
    for key,attribute in [("wrist_pos","pos"),("wrist_quat","quat")]:
        if key in camera:wrist.set(attribute,numbers(camera[key]))
    if "wrist_fovy" in camera:wrist.set("fovy",str(camera["wrist_fovy"]))
    generated = ET.parse(ROOT / "assets/usb_a/usb_a.xml").getroot()
    for item in generated.findall("./default/default"):
        root.find("default").append(deepcopy(item))
    for mesh in generated.findall("./asset/mesh"):
        m = deepcopy(mesh)
        m.set("name", "usb_" + m.get("name"))
        root.find("asset").append(m)
    fixture = ET.SubElement(world, "body", name="usb_fixture",
        pos=numbers([*cfg["usb"]["socket_xy"], cfg["scene"]["table_top"]]),
        euler=numbers([0, 0, cfg["usb"]["socket_yaw"]]))
    # The elevated, rigid pedestal supports the five-millimetre receptacle.
    h = cfg["usb"]["fixture_height"]
    ET.SubElement(fixture, "geom", name="usb_fixture_base", type="box",
        pos=numbers([0,0,h/2]), size=numbers([.015,.015,h/2]),
        rgba=".13 .15 .18 1")
    for original in generated.findall("./worldbody/body"):
        body = deepcopy(original)
        is_plug = original.get("name") == "peg"
        body.set("name", "usb_plug" if is_plug else "usb_socket")
        if is_plug:
            body.find("freejoint").set("name", "usb_plug_free")
            body.set("pos", numbers([*cfg["usb"]["socket_xy"], .08]))
        else:
            body.set("pos", numbers([0,0,h+.0025]))
            ET.SubElement(body,"site",name="usb_entry",pos="0 0 .0025",
                size=".0005",rgba="0 0 0 0",group="5")
        for g in body.findall("geom"):
            old_name=g.get("name")
            g.set("name","usb_"+old_name);g.set("mesh","usb_"+g.get("mesh"))
            g.set("group","1")
            if old_name.startswith("handle"):
                g.set("rgba",".065 .07 .08 1")
            elif old_name.startswith("island"):
                g.set("rgba",".08 .20 .55 1")
            else:
                g.set("rgba",".68 .71 .75 1")
        if is_plug:
            ET.SubElement(body,"site",name="usb_tip",pos="0 0 -.006",
                size=".0005",rgba="0 0 0 0",group="5")
            world.append(body)
        else:
            fixture.append(body)
    root.find("option").set("integrator","implicitfast")
    return ET.tostring(root, encoding="unicode")
