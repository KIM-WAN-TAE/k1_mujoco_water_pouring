"""Call after each MuJoCo step to release the lid once it clears the thread."""
import math


def update_cap_release(model, data, turns=.44, pitch_m=.003):
    equality = model.equality('thread_engagement').id
    if not data.eq_active[equality]:
        return False
    angle = float(data.joint('cap_yaw').qpos[0])
    rise = float(data.joint('cap_lift').qpos[0])
    if angle >= 2*math.pi*turns and rise >= .90*turns*pitch_m:
        data.eq_active[equality] = 0
        return True
    return False
