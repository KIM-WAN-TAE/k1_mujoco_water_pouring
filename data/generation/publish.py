"""Accept newly generated data only after the worker's full replay and metered success checks."""
import hashlib
import json
from pathlib import Path


def publish(folder, jobs):
    folder = Path(folder)
    accepted, rejected = [], []
    for job in jobs:
        key = job['episode_id']
        path = folder / 'attempts' / (key + '.json')
        row = json.loads(path.read_text())
        good = row.get('verified') and row.get('success') and 75 <= row.get('caught_ml', 0) <= 85
        if not good:
            rejected.append({'id': key, 'success': row.get('success'), 'caught_ml': row.get('caught_ml')})
            continue
        raw = folder / row['file']
        with raw.open('rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == row['sha256'], key
        row.update(cut=job['cut'], pair=job['pair'], generation='halfcup_00')
        accepted.append(row)
    manifest = {'complete': len(accepted) == len(jobs), 'requested': len(jobs), 'accepted': len(accepted), 'rejected': rejected, 'files': accepted}
    (folder / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    return manifest
