"""Read every stored frame and validate all episodes and transition timing."""
import argparse,json
from pathlib import Path
from so101_sim2real.dataset import validate_dataset
parser=argparse.ArgumentParser()
parser.add_argument("dataset",type=Path)
parser.add_argument("--report",type=Path)
args=parser.parse_args()
print(json.dumps(validate_dataset(args.dataset,args.report),indent=2))
