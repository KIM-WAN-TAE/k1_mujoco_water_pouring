"""Run the final matched PPO/DAPG protocol in a separate output workspace."""
import argparse
import os
import sys
import time
from pathlib import Path
from policy.common.paths import PROJECT, AUDIT

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=PROJECT / 'outputs/runs' / time.strftime('%Y%m%d_%H%M%S'), help='Fresh run directory; existing run is never overwritten')
    ap.add_argument('--workers', type=int, default=4)
    args, extra = ap.parse_known_args()
    if args.workers < 1 or args.workers > 24:
        ap.error('--workers must be between 1 and 24; start with 4 and monitor resources')
    from policy.common.workspace import prepare
    try:
        out = prepare(args.output)
    except ValueError as e:
        ap.error(str(e))
    os.environ['O'] = str(out)
    os.environ['PANEL'] = 'half_angle'
    os.environ['WORKERS'] = str(args.workers)
    sys.argv = ['vision_half_angle.py', '--response-fit', '--pace', 'pour+sense', *extra]
    # Relative code fingerprints in the retained protocol require this working directory.
    os.chdir(PROJECT / 'runtime/k1')
    import vision_half_angle
    vision_half_angle.main()

if __name__ == '__main__':
    main()
