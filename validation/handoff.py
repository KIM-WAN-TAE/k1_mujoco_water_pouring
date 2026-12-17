"""Check that this folder contains the runtime, assets, data and policy inputs."""
import argparse
import json
import sys
import time
from pathlib import Path
import policy
from policy.common.paths import PROJECT, AUDIT, DATASET


def install_external_path_guard():
    def check(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes)):
            return
        import os
        p = Path(os.fsdecode(args[0])).resolve()
        # Temporary MuJoCo XML and OS libraries are allowed. Creator workspace inputs are not.
        if str(p).startswith('/home/') and not p.is_relative_to(PROJECT):
            raise RuntimeError('External home-directory dependency: ' + str(p))
    sys.addaudithook(check)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--full', action='store_true', help='Load final policy inputs and all BC/DAPG examples')
    ap.add_argument('--render', action='store_true', help='Also render the actual scene to a PNG')
    args = ap.parse_args()
    install_external_path_guard()
    assert sys.version_info[:2] == (3, 12)
    import numpy as np
    import cv2
    import scipy
    import torch
    import mujoco as mj
    for module in [np, cv2, scipy, torch, mj]:
        assert Path(module.__file__).resolve().is_relative_to(PROJECT), module.__file__
    broken, external = [], []
    import os
    for parent, dirs, names in os.walk(PROJECT, followlinks=False):
        dirs[:] = [d for d in dirs if d not in ['__pycache__', '.git']]
        for name in dirs + names:
            p = Path(parent) / name
            if p.is_symlink():
                if not p.exists():
                    broken.append(str(p.relative_to(PROJECT)))
                elif not p.resolve().is_relative_to(PROJECT):
                    external.append(str(p.relative_to(PROJECT)))
    assert not broken and not external, (broken, external)
    rows = json.loads((DATASET / 'manifest.json').read_text())['files']
    assert len(rows) == 96 and all((DATASET / r['file']).is_file() for r in rows)
    from vision_fixed import fixed_model
    model = fixed_model()
    report = {
        'time': time.strftime('%FT%T'), 'project': str(PROJECT),
        'status': 'PASS', 'episodes': len(rows), 'model_nq': model.nq,
        'model_nu': model.nu, 'broken_links': broken, 'external_links': external,
        'python_site_packages_outside_bundle': [], 'full_inputs': False,
    }
    if args.full:
        sys.argv = ['doctor', '--response-fit', '--pace', 'pour+sense']
        import vision_half_match as m
        import vision_half_angle as pipeline
        import vision_angle_student as angle
        # The parent setup is part of the actual fork-based worker initialization protocol.
        m.link.setup()
        angle.init()
        train = m.read(m.BASE / 'plan.json')['demos']
        bc, expert = pipeline.examples(train)
        report.update(full_inputs=True, bc_examples=len(bc[0]), dapg_examples=len(expert[0]))
        m.exp.study.env.close()
    if args.render:
        import subprocess
        p = subprocess.run([str(PROJECT / 'run.sh'), 'view', '--headless'], text=True, capture_output=True)
        if p.returncode:
            raise RuntimeError(p.stderr)
        report['scene_png'] = 'outputs/scene.png'
    # Every imported package/helper must be local; the standard library stays with Python.
    outside = []
    for name, module in sys.modules.items():
        path = getattr(module, '__file__', None)
        if path and ('site-packages' in path or 'dist-packages' in path) and not Path(path).resolve().is_relative_to(PROJECT):
            outside.append(path)
    assert not outside, sorted(set(outside))
    (PROJECT / 'outputs').mkdir(exist_ok=True)
    (PROJECT / 'outputs/handoff_check.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
