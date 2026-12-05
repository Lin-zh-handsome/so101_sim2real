"""Read every stored frame and validate all episodes and transition timing."""
import argparse,json
from pathlib import Path
from so101_sim2real.dataset import validate_dataset
parser=argparse.ArgumentParser()
parser.add_argument("dataset",type=Path)
parser.add_argument("--report",type=Path)
parser.add_argument("--task",choices=["pickplace","usb"],default="pickplace")
args=parser.parse_args()
if args.task=="usb":
    from so101_sim2real.usb_dataset import validate_usb_dataset as validate_dataset
print(json.dumps(validate_dataset(args.dataset,args.report),indent=2))
