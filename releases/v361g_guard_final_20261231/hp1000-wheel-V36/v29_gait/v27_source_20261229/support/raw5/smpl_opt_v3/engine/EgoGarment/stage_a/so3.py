"""SO(3) 与 SMPL 正向运动学工具。"""
from __future__ import annotations

from typing import Iterable, Sequence

import torch

# SMPL-24 父节点索引；根节点为 -1。
SMPL_PARENTS: tuple[int, ...] = (
    -1,
    0,
    0,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    9,
    9,
    12,
    13,
    14,
    16,
    17,
    18,
    19,
    20,
    21,
)


def rotation_matrix_to_r6d(R: torch.Tensor) -> torch.Tensor:
    """
    将旋转矩阵转换为 6D 连续表示。

    单位阵对应 ``[1, 0, 0, 0, 1, 0]``。

    Args:
        R: ``[..., 3, 3]``
    Returns:
        ``[..., 6]``
    """
    shape = R.shape[:-2]
    return R[..., :, :2].transpose(-1, -2).reshape(*shape, 6)


def r6d_to_rotation_matrix(r6d: torch.Tensor) -> torch.Tensor:
    """
    将 6D 表示经 Gram-Schmidt 投影回 SO(3)，全程可微且无奇异点。

    Args:
        r6d: ``[..., 6]``
    Returns:
        ``[..., 3, 3]``
    """
    shape = r6d.shape[:-1]
    a1 = r6d[..., 0:3]
    a2 = r6d[..., 3:6]
    b1 = torch.nn.functional.normalize(a1, dim=-1, eps=1e-8)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = torch.nn.functional.normalize(b2, dim=-1, eps=1e-8)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-1).reshape(*shape, 3, 3)


def axis_angle_to_matrix(aa: torch.Tensor) -> torch.Tensor:
    """
    轴角转旋转矩阵（Rodrigues）。

    Args:
        aa: ``[..., 3]``
    Returns:
        ``[..., 3, 3]``
    """
    shape = aa.shape[:-1]
    aa = aa.reshape(-1, 3)
    # 0 附近直接用 norm 的梯度是 NaN。加在平方和里面，零向量的梯度是 0。
    angle = torch.sqrt(aa.square().sum(dim=-1, keepdim=True) + 1e-12)
    axis = aa / angle
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    zeros = torch.zeros_like(x)
    K = torch.stack(
        (
            zeros,
            -z,
            y,
            z,
            zeros,
            -x,
            -y,
            x,
            zeros,
        ),
        dim=-1,
    ).reshape(-1, 3, 3)
    eye = torch.eye(3, device=aa.device, dtype=aa.dtype).unsqueeze(0).expand(aa.shape[0], -1, -1)
    s = torch.sin(angle)[..., None]
    c = torch.cos(angle)[..., None]
    R = eye + s * K + (1.0 - c) * (K @ K)
    return R.reshape(*shape, 3, 3)


def matrix_to_axis_angle(R: torch.Tensor) -> torch.Tensor:
    """
    旋转矩阵转轴角（对小角度与接近 π 的情况做数值保护）。

    Args:
        R: ``[..., 3, 3]``
    Returns:
        ``[..., 3]``
    """
    shape = R.shape[:-2]
    R = R.reshape(-1, 3, 3)
    cos_theta = ((R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]) - 1.0) * 0.5
    cos_theta = cos_theta.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    theta = torch.acos(cos_theta)
    axis = torch.stack(
        (
            R[:, 2, 1] - R[:, 1, 2],
            R[:, 0, 2] - R[:, 2, 0],
            R[:, 1, 0] - R[:, 0, 1],
        ),
        dim=-1,
    )
    axis_norm = torch.linalg.norm(axis, dim=-1, keepdim=True).clamp_min(1e-8)
    axis = axis / axis_norm

    # 接近 π：用对角元素恢复轴，避免 skew 项数值归零
    near_pi = theta > (torch.pi - 1e-2)
    if bool(near_pi.any()):
        diag = torch.stack((R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]), dim=-1)
        axis_pi = torch.sqrt(((diag + 1.0) * 0.5).clamp_min(0.0))
        # 用符号消歧
        axis_pi_x = torch.copysign(axis_pi[:, 0], R[:, 2, 1] - R[:, 1, 2])
        axis_pi_y = torch.copysign(axis_pi[:, 1], R[:, 0, 2] - R[:, 2, 0])
        axis_pi_z = torch.copysign(axis_pi[:, 2], R[:, 1, 0] - R[:, 0, 1])
        axis_pi = torch.stack((axis_pi_x, axis_pi_y, axis_pi_z), dim=-1)
        axis_pi = axis_pi / torch.linalg.norm(axis_pi, dim=-1, keepdim=True).clamp_min(1e-8)
        axis = torch.where(near_pi.unsqueeze(-1), axis_pi, axis)

    aa = axis * theta.unsqueeze(-1)
    small = theta < 1e-6
    aa = torch.where(small.unsqueeze(-1), torch.zeros_like(aa), aa)
    return torch.nan_to_num(aa, nan=0.0, posinf=0.0, neginf=0.0).reshape(*shape, 3)


def rotation_chordal_loss(R_a: torch.Tensor, R_b: torch.Tensor) -> torch.Tensor:
    """
    弦距离损失 ``||R_a - R_b||_F^2``，全程可微且无 SO(3) 对数奇异点。
    """
    return (R_a - R_b).pow(2).mean()


def rotation_geodesic_surrogate(R_a: torch.Tensor, R_b: torch.Tensor) -> torch.Tensor:
    """
    测地距离的稳定替代：``1 - cos(theta)``，避免 ``Log`` 反传 NaN。
    """
    R = R_a.transpose(-1, -2) @ R_b
    cos_theta = ((R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]) - 1.0) * 0.5
    return (1.0 - cos_theta.clamp(-1.0, 1.0)).mean()


def so3_log(R: torch.Tensor) -> torch.Tensor:
    """``Log: SO(3) -> so(3)``，返回轴角向量 ``[..., 3]``。"""
    return matrix_to_axis_angle(R)


def so3_exp(w: torch.Tensor) -> torch.Tensor:
    """``Exp: so(3) -> SO(3)``。"""
    return axis_angle_to_matrix(w)


def geodesic_distance_deg(R_a: torch.Tensor, R_b: torch.Tensor) -> torch.Tensor:
    """测地距离（度）。"""
    R = R_a.transpose(-1, -2) @ R_b
    cos_theta = ((R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]) - 1.0) * 0.5
    return torch.acos(cos_theta.clamp(-1.0, 1.0)) * (180.0 / torch.pi)


def relative_rotation(R_from: torch.Tensor, R_to: torch.Tensor) -> torch.Tensor:
    """``R_from^T R_to``。"""
    return R_from.transpose(-1, -2) @ R_to


def apply_local_residual(R_base: torch.Tensor, delta_omega: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
    """
    在局部旋转上施加残差：``R_fused = R_base Exp(g * Δω)``。

    Args:
        R_base: ``[..., 3, 3]``
        delta_omega: ``[..., 3]``
        gate: 可选 ``[..., 1]`` 或 ``[...]``
    """
    if gate is not None:
        delta_omega = delta_omega * gate.reshape(*delta_omega.shape[:-1], 1)
    return R_base @ so3_exp(delta_omega)


def forward_kinematics_R(
    R_local: torch.Tensor,
    parents: Sequence[int] = SMPL_PARENTS,
) -> torch.Tensor:
    """
    由局部旋转计算全局旋转。

    Args:
        R_local: ``[T, J, 3, 3]`` 或 ``[B, T, J, 3, 3]``
        parents: 父节点列表
    Returns:
        同形状的全局旋转
    """
    squeeze_batch = False
    if R_local.ndim == 4:
        R_local = R_local.unsqueeze(0)
        squeeze_batch = True
    B, T, J, _, _ = R_local.shape
    globals_list: list[torch.Tensor] = []
    for j, p in enumerate(parents):
        if p < 0:
            globals_list.append(R_local[:, :, j])
        else:
            globals_list.append(globals_list[p] @ R_local[:, :, j])
    R_global = torch.stack(globals_list, dim=2)
    if squeeze_batch:
        return R_global[0]
    return R_global


def replace_local_joints(
    pose_local: torch.Tensor,
    joint_ids: Iterable[int],
    new_locals: torch.Tensor,
) -> torch.Tensor:
    """
    用新的局部旋转替换指定关节。

    Args:
        pose_local: ``[..., 24, 3, 3]``
        joint_ids: 关节索引
        new_locals: ``[..., K, 3, 3]``
    """
    parts = []
    joint_ids = list(joint_ids)
    id_to_new = {j: i for i, j in enumerate(joint_ids)}
    for j in range(pose_local.shape[-3]):
        if j in id_to_new:
            parts.append(new_locals[..., id_to_new[j], :, :])
        else:
            parts.append(pose_local[..., j, :, :])
    return torch.stack(parts, dim=-3)
