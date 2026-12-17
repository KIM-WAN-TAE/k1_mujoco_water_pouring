"""Collect fresh, replay-verified teacher attempts using the 96 accepted scene/job settings."""
import argparse
import json
import os
import sys
import time
from pathlib import Path
import policy
from policy.common.paths import PROJECT
from policy.common.workspace import prepare


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output', type=Path, default=PROJECT / 'outputs/collections' / time.strftime('%Y%m%d_%H%M%S'))
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--limit', type=int, help='Collect the first N jobs, ordered by mirrored pair')
    args = ap.parse_args()
    if not 1 <= args.workers <= 24 or (args.limit is not None and not 1 <= args.limit <= 96):
        ap.error('workers must be 1..24 and limit must be 1..96')
    source = json.loads((PROJECT / 'data/generation/accepted_jobs.json').read_text())
    manifest = json.loads((PROJECT / 'data/water_pouring_96/manifest.json').read_text())['files']
    pairs = {r['id']: r['pair'] for r in manifest}
    jobs = sorted(source['jobs'], key=lambda j: (pairs[j['episode_id']], j['scene']['hand']))
    if args.limit is not None:
        jobs = jobs[:args.limit]
    try:
        out = prepare(args.output, target='halfcup_00')
    except ValueError as e:
        ap.error(str(e))
    os.environ.update(O=str(out), PANEL='halfcup_00', WORKERS=str(args.workers), ROUND='0')
    sys.argv = ['collect', '--response-fit', '--pace', 'pour+sense']
    os.chdir(PROJECT / 'runtime/k1')
    from data.generation.metered import pool_run, run, init, D, atomic_json
    atomic_json(D / 'plan.json', {'jobs': jobs, 'target_ml': 80, 'accepted_ml': [75, 85], 'source': 'bundled accepted job settings'})
    pool_run(jobs, run, init)
    from data.generation.publish import publish
    report = publish(D, jobs)
    (out / 'collection.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(out / 'collection.json')


if __name__ == '__main__':
    main()
