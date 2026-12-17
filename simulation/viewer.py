"""Open the actual K1 water environment or render it without a display."""
import argparse
import json
import time
from pathlib import Path
import policy
from policy.common.paths import PROJECT, DATASET


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--episode', default='left_0004')
    ap.add_argument('--play', action='store_true', help='Play raw commands; SPACE toggles pause')
    ap.add_argument('--headless', action='store_true')
    ap.add_argument('--output', type=Path, default=PROJECT / 'outputs/scene.png')
    ap.add_argument('--tick', type=int, default=0, help='Advance raw commands before the first image')
    ap.add_argument('--seconds', type=float, help='Optional automatic viewer close time')
    args = ap.parse_args()
    rows = json.loads((DATASET / 'manifest.json').read_text())['files']
    row = next((r for r in rows if r['id'] == args.episode), None)
    if row is None:
        ap.error('unknown episode ID')
    import numpy as np
    import mujoco as mj
    from vision_fixed import FixedEnv, fixed_model
    from vision_halfcup import enable_camera
    enable_camera()
    model = fixed_model()
    model.vis.quality.offsamples = 0
    model.vis.global_.offheight = max(720, model.vis.global_.offheight)
    env = FixedEnv(model, camera=True)
    env.camera.clear_water = True
    with np.load(DATASET / row['file']) as raw:
        actions = raw['joint_target']
    if not 0 <= args.tick <= len(actions):
        ap.error('tick is outside the demonstration')
    env.right = row['hand'] == 'right'
    env.reset(row['scene']['seed'], row['scene']['placement'], horizon=len(actions))
    tick = 0
    try:
        for cmd in actions[:args.tick]:
            env.step(cmd)
            tick += 1
        cam = mj.MjvCamera()
        cam.lookat[:] = [.32, -.61784863, 1.02]
        cam.distance, cam.azimuth, cam.elevation = 1.45, 0, -25
        if args.headless:
            from PIL import Image
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with mj.Renderer(model, height=720, width=960) as renderer:
                renderer.update_scene(env.data, camera=cam)
                Image.fromarray(renderer.render()).save(args.output)
            print(args.output.resolve())
            return
        from simulation.desktop import show
        show(env, actions, tick, cam, play=args.play, seconds=args.seconds)
    finally:
        env.close()


if __name__ == '__main__':
    main()
