"""Rebuild the final demonstration labels and angular calibration in a fresh local workspace."""
import argparse
import os
import runpy
import shutil
import sys
import time
from pathlib import Path
import policy
from policy.common.paths import PROJECT
from policy.common.workspace import prepare

STAGES = {
    'dapg-labels': ('half_dapg', 'data.generation.label_dapg'),
    'angle-observations': ('half_angle_data', 'data.generation.label_angle'),
    'angle-fit': ('half_angle_data', 'data.generation.fit_angle'),
    'angle-labels': ('half_angle_labels', 'data.generation.relabel_angle'),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=STAGES)
    ap.add_argument('--output', type=Path, default=PROJECT / 'outputs/labels' / time.strftime('%Y%m%d_%H%M%S'))
    ap.add_argument('--workers', type=int, default=1)
    args = ap.parse_args()
    if not 1 <= args.workers <= 24:
        ap.error('workers must be 1..24')
    target, module = STAGES[args.stage]
    try:
        out = prepare(args.output, target=target)
    except ValueError as e:
        ap.error(str(e))
    if args.stage == 'angle-fit':
        from policy.common.paths import AUDIT
        shutil.copytree(AUDIT / 'fix/half_angle_data', out / 'fix/half_angle_data', dirs_exist_ok=True)
    os.environ.update(O=str(out), PANEL=target, WORKERS=str(args.workers))
    sys.argv = [module, '--response-fit', '--pace', 'pour+sense']
    os.chdir(PROJECT / 'runtime/k1')
    runpy.run_module(module, run_name='__main__')


if __name__ == '__main__':
    main()
