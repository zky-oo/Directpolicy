"""Per-episode forward-geometry summary used by the B0-6 report.

Pure numpy so it can be unit tested without torch.

口径声明（规划者 v19 §5 B 冻结）:
  forward_speed_last_1s_mps  首帧朝向坐标系下前向轴速度在最后 1 s 的均值, 单位 m/s
  total_forward_distance_m   首帧朝向坐标系下沿前向轴的累计位移, 单位 m
  lateral_offset_max_abs_m   首帧朝向坐标系下横向偏移绝对值的最大值, 单位 m

前向轴与横向轴都由**首帧朝向** yaw[0] 建立, 三个量同坐标系。
total_forward_distance_m ≠ 教师 dist（教师 dist 是世界 x 位移）, 两口径禁止相减。
"""
import numpy as np


def heading(quaternion):
    x, y, z, w = quaternion.T
    return np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def forward_geometry(root_pos, root_rot, dt):
    """Return (forward_speed_last_1s_mps, total_forward_distance_m, lateral_offset_max_abs_m)."""
    position = np.asarray(root_pos)[:, :2]
    if len(position) < 2:
        return None, None, None
    yaw = heading(np.asarray(root_rot))
    axis = np.array([np.cos(yaw[0]), np.sin(yaw[0])])
    delta = np.diff(position, axis=0)/dt
    forward = delta @ axis
    n_last = max(1, int(round(1.0/dt)))
    last = forward[-n_last:] if len(forward) > n_last else forward
    lateral = (-np.sin(yaw[0])*(position[:, 0]-position[0, 0])
               +np.cos(yaw[0])*(position[:, 1]-position[0, 1]))
    # forward 是每步位移在前向轴上的投影, 求和*dt 后等于首帧前向轴上的净位移（望远镜求和）。
    return float(last.mean()), float(forward.sum()*dt), float(np.abs(lateral).max())
