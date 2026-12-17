"""Check the released 96 episodes without modifying raw data."""
import argparse
import hashlib
import json
from collections import Counter
from policy.common.paths import DATASET


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--hash', action='store_true', help='Verify all 96 raw SHA-256 values')
    args = ap.parse_args()
    rows = json.loads((DATASET / 'manifest.json').read_text())['files']
    assert len(rows) == 96 and len({r['id'] for r in rows}) == 96
    assert Counter(r['hand'] for r in rows) == {'left': 48, 'right': 48}
    pairs = {}
    for r in rows:
        assert r['verified'] and r['success'] and 75 <= r['caught_ml'] <= 85
        assert r['split'] == 'train'
        pairs.setdefault(r['pair'], []).append(r['hand'])
        f = DATASET / r['file']
        assert f.is_file() and (DATASET / r['metadata']).is_file()
        if args.hash:
            with f.open('rb') as stream:
                assert hashlib.file_digest(stream, 'sha256').hexdigest() == r['sha256'], r['id']
    assert len(pairs) == 48 and all(sorted(h) == ['left', 'right'] for h in pairs.values())
    print(json.dumps({'episodes': 96, 'paired_layouts': 48, 'left': 48, 'right': 48, 'raw_hashes_checked': args.hash, 'status': 'PASS'}))


if __name__ == '__main__':
    main()
