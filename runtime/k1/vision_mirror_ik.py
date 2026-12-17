"""Solve the remaining arm axes when a shoulder would cross its mechanical stop."""
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation
from water_task import frame

def bounded_ik(e,side,point,rotation,iterations):
    arm,dofs=e.robot.arm[side],e.arm_dofs[side]
    ik=e.robot.ik
    goal=point-rotation@e.robot.pinch_offset[side]
    bounds=e.robot.bounds[side]
    for _ in range(iterations+2):
        mj.mj_kinematics(e.model,ik)
        mj.mj_comPos(e.model,ik)
        pos,R=frame(ik,side+'_palm_tcp')
        error=np.r_[goal-pos,.14*Rotation.from_matrix(rotation@R.T).as_rotvec()]
        if np.linalg.norm(error)<.00022:break
        mj.mj_jacBody(e.model,ik,e.jac_pos,e.jac_rot,e.palms[side])
        J=np.r_[e.jac_pos[:,dofs],.14*e.jac_rot[:,dofs]]
        q=ik.qpos[arm]
        free=np.ones(7,dtype=bool)
        step=np.zeros(7)
        for _j in range(7):
            A=J[:,free]
            step[free]=A.T@np.linalg.solve(A@A.T+.00022*np.eye(6),error-J[:,~free]@step[~free])
            violated=free&((q+step<bounds[0])|(q+step>bounds[1]))
            if not violated.any():break
            step[violated]=(np.clip(q+step,*bounds)-q)[violated]
            free[violated]=False
        ik.qpos[arm]=np.clip(q+np.clip(step,-.14,.14),*bounds)
    e.last_error[side]=np.linalg.norm(error[:3])
    e.robot.target[arm]=ik.qpos[arm]
