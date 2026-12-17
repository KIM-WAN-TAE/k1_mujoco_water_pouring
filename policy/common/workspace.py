"""Prepare a new output tree while sharing immutable historical calibration inputs."""
from pathlib import Path
import os
from policy.common.paths import AUDIT


def prepare(output, target='half_angle'):
    out = Path(output).expanduser().resolve()
    if out.exists():
        raise ValueError('output already exists; use a fresh output directory')
    if out == AUDIT or AUDIT in out.parents:
        raise ValueError('choose an output outside the original audit directory')
    fix = out / 'fix'
    fix.mkdir(parents=True)
    for source in (AUDIT / 'fix').iterdir():
        if source.name != target:
            (fix / source.name).symlink_to(os.path.relpath(source, fix), target_is_directory=source.is_dir())
    (fix / target).mkdir()
    return out
