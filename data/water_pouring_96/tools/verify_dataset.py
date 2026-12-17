from pathlib import Path
import hashlib,json
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
m=json.load(open(ROOT/'manifest.json'))
rows=m['files']
assert len(rows)==96 and len({r['id'] for r in rows})==96
assert Counter(r['hand'] for r in rows)=={'left':48,'right':48}
for r in rows:
    p=ROOT/r['file']
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    assert h.hexdigest()==r['sha256'],r['id']
    with np.load(p,allow_pickle=False) as z:
        assert z['head_rgb'].shape==(r['images'],180,320,3)
        assert z['joint_target'].shape==(r['commands'],38)
        assert np.array_equal(z['observation_tick'],np.arange(0,r['commands'],4))
        for key in z.files:assert np.isfinite(z[key]).all(),(r['id'],key)
    print(r['id'],'OK',flush=True)
print('96 episodes verified')
