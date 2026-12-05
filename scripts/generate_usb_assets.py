"""Optional static-asset regeneration; mjfit is not a runtime dependency."""
from pathlib import Path
import argparse,sys,json,shutil
from so101_sim2real.config import ROOT

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,required=True,help="Pinned mjfit source checkout")
    parser.add_argument("--dependencies",type=Path)
    args=parser.parse_args()
    sys.path.insert(0,str(args.source/"src"))
    if args.dependencies:sys.path.insert(0,str(args.dependencies))
    import mjfit
    out=ROOT/"assets/usb_a";out.mkdir(parents=True,exist_ok=True)
    (out/"nominal.xml").write_text(mjfit.build("usb_a",standalone=False))
    (out/"usb_a.xml").write_text(mjfit.build("usb_a",standalone=False,
        handle={"type":"rect","width":.025,"height":.025},peg_mass=.020))
    shutil.copyfile(args.source/"LICENSE",out/"LICENSE_mjfit")
    shutil.copyfile(args.source/"src/mjfit/configs/pegs/usb_a.yaml",out/"upstream_usb_a.yaml")
    print("Static assets regenerated; opening/tongue/clearance unchanged.")

if __name__=="__main__":main()
