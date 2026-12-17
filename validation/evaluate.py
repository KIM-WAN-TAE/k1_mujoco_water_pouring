"""Evaluate an explicitly selected PPO or DAPG checkpoint in held-out MuJoCo scenes."""
import argparse
import os
import sys
import shutil
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from policy.common.paths import PROJECT
from policy.common.workspace import prepare


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--algorithm', choices=['ppo', 'dapg'], required=True)
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--split', choices=['development', 'independent'], default='independent')
    ap.add_argument('--output', type=Path, default=PROJECT / 'outputs/evaluations' / time.strftime('%Y%m%d_%H%M%S'))
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--limit', type=int, help='Optional smoke subset; never reported as a full evaluation')
    args = ap.parse_args()
    if not args.checkpoint.is_file():
        ap.error('checkpoint does not exist')
    if not 1 <= args.workers <= 24 or (args.limit is not None and args.limit < 1):
        ap.error('invalid workers or limit')
    checkpoint = args.checkpoint.resolve()
    volumes = [checkpoint.parent / (h + '_volume.npz') for h in ('left', 'right')]
    if not all(f.is_file() for f in volumes):
        ap.error('checkpoint directory must contain left_volume.npz and right_volume.npz calibration files')
    try:
        out = prepare(args.output)
    except ValueError as e:
        ap.error(str(e))
    for f in volumes:
        shutil.copy2(f, out / 'fix/half_angle' / f.name)
    os.environ['O'] = str(out)
    os.environ['PANEL'] = 'half_angle'
    os.environ['WORKERS'] = str(args.workers)
    os.chdir(PROJECT / 'runtime/k1')
    sys.argv = ['evaluation', '--response-fit', '--pace', 'pour+sense']
    import vision_half_match as m
    import vision_angle_student as angle
    jobs = m.read(m.ROOT / (args.split + '.json'))['jobs']
    total = len(jobs)
    if args.limit is not None:
        jobs = jobs[:args.limit]
    state = m.link.read_pt(checkpoint)
    guard = m.Guard('evaluation')
    guard.file = m.D / 'resources.jsonl'
    guard.check(True)
    calls = [(args.algorithm, ('evaluate', j, False, state, 0)) for j in jobs]
    with ProcessPoolExecutor(args.workers, mp_context=m.link.setup(), initializer=angle.init) as pool:
        m.run(pool, guard, calls, worker=angle.work)
    rows = m.training_rows(m.D / 'evaluate', len(jobs))
    m.atomic_json(out / 'evaluation.json', {
        'algorithm': args.algorithm, 'checkpoint': str(checkpoint),
        'checkpoint_sha256': m.link.digest(checkpoint), 'split': args.split,
        'evaluated': len(rows), 'total': total, 'complete_split': len(rows) == total,
        'score': m.summary(rows),
    })
    print(out / 'evaluation.json')


if __name__ == '__main__':
    main()
