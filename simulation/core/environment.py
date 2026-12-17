"""State-based fixed-base tabletop environment and parallel rollouts."""
from concurrent.futures import ThreadPoolExecutor

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from scene import BOTTLE, CUP, CUP_RADIUS, LEFT_GRIP, NECK, RIGHT_GRIP, RIM, TABLE, load_model
from ikea_hx4_control import FixedArms, frame
from test_ikea_peanut_mix import MIRROR, PINCH

DT = .04
HORIZON = 225
ACTION_DIM = 10
TIMESTEP_INDEX = 21
THREAD_RAD = 1.05
THREAD_RISE = .006
WATER_ML = 160.
TARGET_ML = 75.
MAX_SPILL_ML = 8.
WORKSPACE_ORIGIN = np.array([.27, -.78, .96])
POSITION_SCALE = np.array([.17, .25, .22])
ANGLE_SCALE = 2.10
OPEN_HAND = np.array([0, .20, -.20, 0, .20, .20, 0, .20, .20, 0, .20, .20])
GRAVITY = np.array([0., 0., -9.81])


def quaternion(rotation):
    return Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]]


def normalize_action(left, right, tilt, twist, grip_left, grip_right):
    return np.clip(np.r_[(left-WORKSPACE_ORIGIN)/POSITION_SCALE, tilt/ANGLE_SCALE, grip_left,
                        (right-WORKSPACE_ORIGIN)/POSITION_SCALE, twist/ANGLE_SCALE, grip_right], -1, 1)


class PourEnv:
    def __init__(self, model=None):
        self.model = load_model() if model is None else model
        self.robot = FixedArms(self.model)
        self.data = self.robot.d
        self.default_target = self.robot.target.copy()
        self.substeps = round(DT/self.model.opt.timestep)
        self.names = ('water_bottle', 'bottle_cap')
        self.anchors = {item: self.model.body(item+'_anchor').mocapid[0] for item in self.names}
        self.weld = {item: self.model.equality(item+'_hold').id for item in self.names}
        self.palms = {side: self.model.body(side+'_palm_tcp').id for side in self.robot.arm}
        self.arm_dofs = {
            side: np.array([self.model.jnt_dofadr[self.model.joint(name).id] for name in
                            (f'{side}_{joint}_joint' for joint in (
                                'shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow',
                                'wrist_roll', 'wrist_pitch', 'wrist_yaw'))])
            for side in self.robot.arm
        }
        self.jac_pos = np.zeros((3, self.model.nv))
        self.jac_rot = np.zeros_like(self.jac_pos)
        self.last_error = dict.fromkeys(self.robot.arm, 0.)

    def set_body(self, name, position, rotation=np.eye(3)):
        start = self.model.joint(name + '_free').qposadr[0]
        self.data.qpos[start:start+7] = np.r_[position, quaternion(rotation)]

    def anchor(self, name, position, rotation):
        i = self.anchors[name]
        self.data.mocap_pos[i] = position
        self.data.mocap_quat[i] = quaternion(rotation)

    def reset(self, seed):
        rng = np.random.default_rng(seed)
        self.seed = seed
        scenario = seed % 3 - 1
        self.bottle_start = BOTTLE + [scenario*.009+rng.uniform(-.003,.003), rng.uniform(-.006,.006), 0.]
        self.cup_start = CUP + [scenario*.013+rng.uniform(-.004,.004), rng.uniform(-.007,.007), 0.]
        self.water_rate = rng.uniform(77., 90.)
        self.bottle = self.names[0]
        self.cap = self.names[1]
        self.holds = {}
        self.cap_started = None
        self.opened = False
        self.parked = False
        self.angle = 0.
        self.water = WATER_ML
        self.caught = self.spilled = 0.
        self.drops = []
        self.ticks = 0
        self.done = False
        self.grips = np.zeros(2)
        mj.mj_resetData(self.model, self.data)
        self.robot.target[:] = self.default_target
        self.data.qpos[:] = self.default_target
        self.set_body(self.bottle, self.bottle_start)
        self.set_body(self.cap, self.bottle_start + [0, 0, NECK])
        self.anchor(self.cap, self.bottle_start + [0, 0, NECK], np.eye(3))
        self.data.mocap_pos[self.model.body('paper_cup').mocapid[0]] = self.cup_start
        mj.mj_forward(self.model, self.data)
        left, right = self.home()
        action = normalize_action(left, right, 0., 0., -1., -1.)
        self.control(action, iterations=14)
        self.data.qpos[self.robot.control] = self.robot.target[self.robot.control]
        mj.mj_forward(self.model, self.data)
        for _ in range(35):
            self.physics_step()
        return self.observe()

    def home(self):
        return (self.bottle_start + LEFT_GRIP + [.012, -.053, .025],
                self.bottle_start + [0, 0, NECK] + RIGHT_GRIP + [.018, .065, .034])

    def palm(self, side):
        return frame(self.data, f'{side}_palm_tcp')

    def control(self, action, iterations=4):
        self.robot.ik.qpos[:] = self.robot.target
        for side, command, axis in zip(('left', 'right'), action.reshape(2, 5), ('x', 'z')):
            point = WORKSPACE_ORIGIN + POSITION_SCALE*command[:3]
            rotation = Rotation.from_euler(axis, command[3]*ANGLE_SCALE).as_matrix() @ self.robot.rot[side]
            self.solve(side, point, rotation, iterations)
            handedness = 1 if side == 'left' else MIRROR
            close = np.clip(.82 + .18*command[4], 0., 1.)
            self.robot.target[self.robot.hand[side]] = (OPEN_HAND*(1-close)+PINCH*close)*handedness
        self.grips[:] = action[[4, 9]]

    def solve(self, side, point, rotation, iterations):
        arm, dofs = self.robot.arm[side], self.arm_dofs[side]
        ik = self.robot.ik
        goal = point - rotation @ self.robot.pinch_offset[side]
        bounds = self.robot.bounds[side]
        for _ in range(iterations):
            mj.mj_kinematics(self.model, ik)
            mj.mj_comPos(self.model, ik)
            position, orient = frame(ik, side+'_palm_tcp')
            error = np.r_[goal-position, .14*Rotation.from_matrix(rotation @ orient.T).as_rotvec()]
            if np.linalg.norm(error) < .00022:
                break
            mj.mj_jacBody(self.model, ik, self.jac_pos, self.jac_rot, self.palms[side])
            J = np.r_[self.jac_pos[:, dofs], .14*self.jac_rot[:, dofs]]
            update = J.T @ np.linalg.solve(J @ J.T + .00022*np.eye(6), error)
            ik.qpos[arm] = np.clip(ik.qpos[arm]+np.clip(update, -.28, .28), *bounds)
        self.last_error[side] = np.linalg.norm(error[:3])
        self.robot.target[arm] = ik.qpos[arm]

    def physics_step(self):
        self.data.ctrl[:] = self.robot.target[self.robot.control]
        self.data.qfrc_applied[self.robot.dofs] = self.data.qfrc_bias[self.robot.dofs]
        mj.mj_step(self.model, self.data)

    def attach(self, item, side):
        pos, rot = self.palm(side)
        item_pos, item_rot = frame(self.data, item)
        self.holds[item] = side, rot.T @ (item_pos-pos), rot.T @ item_rot
        self.anchor(item, item_pos, item_rot)
        self.data.eq_active[self.weld[item]] = True

    def operate_grasps(self):
        pos, rot = frame(self.data, self.bottle)
        cap_pos, cap_rot = frame(self.data, self.cap)
        left_tip = self.robot.tip(self.data, 'left')
        right_tip = self.robot.tip(self.data, 'right')
        if self.bottle not in self.holds and self.grips[0] > .28:
            if np.linalg.norm(left_tip - (pos + rot @ LEFT_GRIP)) < .033:
                self.attach(self.bottle, 'left')
        if self.bottle in self.holds and self.grips[0] < -.28:
            del self.holds[self.bottle]
            self.data.eq_active[self.weld[self.bottle]] = False

        if not self.opened:
            _, right = self.palm('right')
            if self.grips[1] < -.12:
                self.cap_started = None
            elif self.grips[1] > .28 and self.cap_started is None and self.bottle in self.holds:
                if np.linalg.norm(right_tip - (cap_pos + cap_rot @ RIGHT_GRIP)) < .041:
                    self.cap_started = rot.T @ right
            if self.cap_started is not None:
                delta = (rot.T @ right) @ self.cap_started.T
                turn = np.arctan2(delta[1, 0], delta[0, 0])
                if turn >= THREAD_RAD:
                    self.opened = True
                    self.angle = THREAD_RAD
                    self.attach(self.cap, 'right')
                else:
                    self.angle = float(np.clip(turn, 0., THREAD_RAD))
            if not self.opened:
                relative = Rotation.from_euler('z', self.angle).as_matrix()
                self.anchor(self.cap, pos+rot @ [0, 0, NECK+THREAD_RISE*self.angle/THREAD_RAD], rot @ relative)
        elif self.cap in self.holds and self.grips[1] < -.28:
            del self.holds[self.cap]
            self.data.eq_active[self.weld[self.cap]] = False

        for item, (side, rel_pos, rel_rot) in self.holds.items():
            pos, rot = self.palm(side)
            self.anchor(item, pos+rot @ rel_pos, rot @ rel_rot)
        if self.opened and self.cap not in self.holds:
            cap_pos = self.data.body(self.cap).xpos
            cap_clearance = np.linalg.norm(cap_pos[:2]-self.bottle_start[:2])
            self.parked = bool(cap_clearance > .085 and TABLE-.01 < cap_pos[2] < TABLE+.045)

    def fluid_step(self, dt):
        position, rotation = frame(self.data, self.bottle)
        lip = position+rotation @ [0, 0, NECK+.010]
        direction = rotation[:, 2]
        tilt_factor = np.clip((-direction[2]+.10)/.56, 0., 1.)
        if self.opened and self.water > 0 and tilt_factor > 0 and lip[2] > TABLE:
            volume = min(self.water, self.water_rate*tilt_factor*dt)
            self.water -= volume
            self.drops.append((lip, .26*direction, float(volume)))

        pending = []
        center = self.cup_start[:2]
        rim = self.cup_start[2]+RIM
        for point, speed, volume in self.drops:
            moved = point+speed*dt+.5*GRAVITY*dt**2
            if point[2] >= rim > moved[2]:
                alpha = (point[2]-rim)/(point[2]-moved[2])
                crossing = point[:2]+alpha*(moved[:2]-point[:2])
                if np.linalg.norm(crossing-center) <= CUP_RADIUS-.003:
                    self.caught += volume
                    continue
            if moved[2] <= TABLE:
                self.spilled += volume
            else:
                pending.append((moved, speed+GRAVITY*dt, volume))
        self.drops = pending

    def observe(self):
        pos, rot = frame(self.data, self.bottle)
        lid, _ = frame(self.data, self.cap)
        left = self.robot.tip(self.data, 'left')
        right = self.robot.tip(self.data, 'right')
        return np.asarray(np.r_[
            (self.bottle_start-WORKSPACE_ORIGIN)/POSITION_SCALE,
            (self.cup_start-WORKSPACE_ORIGIN)/POSITION_SCALE,
            (pos-WORKSPACE_ORIGIN)/POSITION_SCALE, rot[:, 2],
            (lid-WORKSPACE_ORIGIN)/POSITION_SCALE,
            (left-WORKSPACE_ORIGIN)/POSITION_SCALE, (right-WORKSPACE_ORIGIN)/POSITION_SCALE,
            self.ticks/HORIZON, self.angle/THREAD_RAD, self.opened, self.parked,
            self.bottle in self.holds, self.cap in self.holds,
            self.water/WATER_ML, self.caught/WATER_ML, self.spilled/WATER_ML,
        ], dtype=np.float32)

    def info(self):
        bottle_pos, rotation = frame(self.data, self.bottle)
        upright = bool(rotation[2, 2] > .92 and bottle_pos[2] > TABLE)
        success = self.opened and self.parked and self.caught >= TARGET_ML and self.spilled <= MAX_SPILL_ML and upright
        return dict(seed=self.seed, success=bool(success), opened=self.opened, cap_parked=self.parked,
                    thread_rad=self.angle, caught_ml=round(self.caught, 3), spilled_ml=round(self.spilled, 3),
                    bottle_remaining_ml=round(self.water, 3), in_flight_ml=round(sum(drop[2] for drop in self.drops), 3),
                    upright=upright, steps=self.ticks, bottle_start=self.bottle_start.tolist(),
                    cup_start=self.cup_start.tolist())

    def step(self, action):
        if self.done:
            raise RuntimeError('Reset the environment before stepping after the episode.')
        action = np.asarray(action)
        if action.shape != (ACTION_DIM,) or not np.isfinite(action).all():
            raise ValueError(f'Expected {ACTION_DIM} finite control values.')
        opened_before, angle_before, caught_before, spill_before = self.opened, self.angle, self.caught, self.spilled
        self.control(np.clip(action, -1, 1))
        for substep in range(self.substeps):
            if substep % 5 == 0:
                self.operate_grasps()
            self.physics_step()
        self.fluid_step(DT)
        self.ticks += 1
        self.done = self.ticks >= HORIZON or bool(self.data.warning.number.any())
        info = self.info()
        reward = (.35*(self.angle-angle_before) + 2.*(self.opened-opened_before)
                  + .05*(self.caught-caught_before) - .12*(self.spilled-spill_before))
        if self.done:
            reward += 7.*info['success']
        return self.observe(), float(reward), self.done, info


class ParallelPour:
    """One immutable model, one MjData and one randomized state per worker."""
    def __init__(self, workers):
        if workers < 1:
            raise ValueError('workers must be positive')
        model = load_model()
        self.envs = [PourEnv(model) for _ in range(workers)]
        self.pool = ThreadPoolExecutor(max_workers=workers)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.pool.shutdown()

    def reset(self, seeds):
        pairs = zip(self.envs, seeds, strict=True)
        return np.stack(list(self.pool.map(lambda pair: pair[0].reset(pair[1]), pairs)))

    def step(self, actions):
        pairs = zip(self.envs, actions, strict=True)
        def advance(pair):
            env, action = pair
            if env.done:
                return env.observe(), 0., True, env.info()
            return env.step(action)

        outcomes = list(self.pool.map(advance, pairs))
        obs, rewards, done, info = zip(*outcomes)
        return np.stack(obs), np.asarray(rewards), np.asarray(done), list(info)
