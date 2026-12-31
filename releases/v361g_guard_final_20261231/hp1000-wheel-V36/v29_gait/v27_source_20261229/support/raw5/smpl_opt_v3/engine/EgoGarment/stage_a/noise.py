"""HaMeR 风格的合成视觉观测噪声（置信度按完整 SO(3) 时序）。"""
from __future__ import annotations

import torch

from . import config
from .so3 import geodesic_distance_deg, so3_exp


def temporal_so3_confidence(
    R_obs: torch.Tensor,
    mask: torch.Tensor,
    times_s: torch.Tensor | None = None,
    *,
    jump_reference_deg: float = config.NOISE_JUMP_REFERENCE_DEG,
    fps: float = config.FPS,
) -> torch.Tensor:
    """
    用相邻新鲜观测之间的完整 SO(3) 测地角估计置信度。

    与真实录制预处理共用同一公式::

        deg = geodesic_deg(R_{t-1}, R_t)
        conf = 1 / (1 + (deg / jump_reference_deg)^2)

    使用测地角而非 °/s：训练窗口几乎逐帧可见时，角速度口径会把正常抖动
    系统性压成低置信；测地角对稠密/稀疏观测更一致。180° 翻掌仍接近 0。

    Args:
        R_obs: ``[T, 3, 3]``
        mask: ``[T]``，>0.5 视为新鲜观测
        times_s: 保留参数以兼容调用方；当前公式不依赖时间戳
        jump_reference_deg: 测地角软阈值（度）
        fps: 保留参数以兼容调用方
    """
    del times_s, fps  # 测地角口径不使用；保留签名避免打散调用点
    count = R_obs.shape[0]
    device, dtype = R_obs.device, R_obs.dtype
    conf = torch.zeros(count, device=device, dtype=dtype)
    visible = mask > 0.5
    if not bool(visible.any()):
        return conf

    index = torch.arange(count, device=device)
    vis_idx = index[visible]
    conf[vis_idx[0]] = 1.0
    if vis_idx.numel() == 1:
        return conf

    degrees = geodesic_distance_deg(R_obs[vis_idx[:-1]], R_obs[vis_idx[1:]])
    conf[vis_idx[1:]] = 1.0 / (1.0 + (degrees / float(jump_reference_deg)) ** 2)
    return conf


def synthesize_orientation_observation(
    R_gt: torch.Tensor,
    *,
    jitter_std: float = config.NOISE_JITTER_STD_RAD,
    correlated_jitter_std: float = config.NOISE_CORRELATED_JITTER_STD_RAD,
    correlated_jitter_rho: float = config.NOISE_CORRELATED_JITTER_RHO,
    burst_prob: float = config.NOISE_BURST_PROB,
    burst_std: float = config.NOISE_BURST_STD_RAD,
    burst_len_min: int = config.NOISE_BURST_LEN_MIN,
    burst_len_max: int = config.NOISE_BURST_LEN_MAX,
    bias_std: float = config.NOISE_BIAS_STD_RAD,
    bias_len_min: int = config.NOISE_BIAS_LEN_MIN,
    bias_len_max: int = config.NOISE_BIAS_LEN_MAX,
    flip_prob: float = config.NOISE_FLIP_PROB,
    drop_prob: float = config.NOISE_DROP_PROB,
    drop_len_min: int = config.NOISE_DROP_LEN_MIN,
    drop_len_max: int = config.NOISE_DROP_LEN_MAX,
    jump_reference_deg: float = config.NOISE_JUMP_REFERENCE_DEG,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    将理想全局朝向退化为间歇性、带噪声的视觉观测。

    输入噪声由逐帧白噪声、AR(1) 相关扰动、短时 burst 和分段偏置共同组成。
    ``conf`` 在噪声与丢帧确定后，按相邻可见帧的完整 SO(3) 测地角计算；
    burst / 180° 翻转会自然降低置信度。

    Args:
        R_gt: ``[T, 3, 3]`` 理想全局朝向（手或头）
    Returns:
        ``R_obs [T,3,3]``, ``mask [T]``, ``conf [T]``, ``dt_last [T]``
    """
    T = R_gt.shape[0]
    device, dtype = R_gt.device, R_gt.dtype

    def _rand(shape):
        if generator is None:
            return torch.rand(shape, device=device, dtype=dtype)
        return torch.rand(shape, device=device, dtype=dtype, generator=generator)

    def _randn(shape):
        if generator is None:
            return torch.randn(shape, device=device, dtype=dtype)
        return torch.randn(shape, device=device, dtype=dtype, generator=generator)

    def _randint(low, high):
        if generator is None:
            return int(torch.randint(low, high + 1, (1,)).item())
        return int(torch.randint(low, high + 1, (1,), generator=generator).item())

    white_jitter = _randn((T, 3)) * jitter_std
    correlated_jitter = torch.zeros(T, 3, device=device, dtype=dtype)
    if correlated_jitter_std > 0.0:
        rho = float(max(0.0, min(correlated_jitter_rho, 0.999)))
        innovation_std = correlated_jitter_std * (max(1.0 - rho * rho, 1e-6) ** 0.5)
        correlated_jitter[0] = _randn((3,)) * correlated_jitter_std
        for frame in range(1, T):
            correlated_jitter[frame] = (
                rho * correlated_jitter[frame - 1] + _randn((3,)) * innovation_std
            )

    burst_jitter = torch.zeros(T, 3, device=device, dtype=dtype)
    t = 0
    while t < T:
        if float(_rand((1,)).item()) < burst_prob:
            end = min(T, t + max(1, _randint(burst_len_min, burst_len_max)))
            burst_axis_angle = _randn((3,)) * burst_std
            # 同一短段共享主要偏移，并叠加少量逐帧抖动。
            burst_jitter[t:end] = burst_axis_angle + _randn((end - t, 3)) * (burst_std * 0.15)
            t = end
        else:
            t += 1

    R_obs = R_gt @ so3_exp(white_jitter + correlated_jitter + burst_jitter)
    mask = torch.ones(T, device=device, dtype=dtype)

    t = 0
    while t < T:
        length = _randint(bias_len_min, bias_len_max)
        end = min(T, t + max(1, length))
        if float(_rand((1,)).item()) < 0.35:
            R_obs[t:end] = R_obs[t:end] @ so3_exp(_randn((3,)) * bias_std)
        t = end

    flip_flags = _rand((T,)) < flip_prob
    if bool(flip_flags.any()):
        R_flip = so3_exp(torch.tensor([3.14159265, 0.0, 0.0], device=device, dtype=dtype))
        R_obs = torch.where(flip_flags.view(T, 1, 1), R_obs @ R_flip, R_obs)

    t = 0
    while t < T:
        if float(_rand((1,)).item()) < drop_prob:
            end = min(T, t + max(1, _randint(drop_len_min, drop_len_max)))
            mask[t:end] = 0.0
            t = end
        else:
            t += 1

    eye = torch.eye(3, device=device, dtype=dtype).expand(T, 3, 3)
    R_obs = torch.where(mask.view(T, 1, 1) > 0.5, R_obs, eye)

    visible = mask > 0.5
    idx = torch.arange(T, device=device)
    last_visible = torch.where(visible, idx, torch.full_like(idx, -1))
    last_visible = torch.cummax(last_visible, dim=0).values
    dt_last = (idx - last_visible).clamp_min(0).to(dtype) / config.FPS
    dt_last = torch.where(last_visible >= 0, dt_last, (idx + 1).to(dtype) / config.FPS)
    dt_last = torch.where(visible, torch.zeros_like(dt_last), dt_last)

    conf = temporal_so3_confidence(
        R_obs,
        mask,
        jump_reference_deg=jump_reference_deg,
    )
    # 轻微乘性抖动，模拟真实 conf 估计噪声；丢帧保持 0
    conf = conf * (0.75 + 0.25 * _rand((T,))) * mask
    return R_obs, mask, conf, dt_last


def _time_since_last_observation(mask: torch.Tensor, fps: float = config.FPS) -> torch.Tensor:
    """由 mask 重算 ``dt``（秒），可见帧为 0。"""
    count = mask.shape[0]
    device, dtype = mask.device, mask.dtype
    idx = torch.arange(count, device=device)
    visible = mask > 0.5
    last_visible = torch.where(visible, idx, torch.full_like(idx, -1))
    last_visible = torch.cummax(last_visible, dim=0).values
    dt_last = (idx - last_visible).clamp_min(0).to(dtype) / float(fps)
    dt_last = torch.where(last_visible >= 0, dt_last, (idx + 1).to(dtype) / float(fps))
    return torch.where(visible, torch.zeros_like(dt_last), dt_last)


def apply_handedness_swap_corruption(
    R_left: torch.Tensor,
    mask_left: torch.Tensor,
    conf_left: torch.Tensor,
    R_right: torch.Tensor,
    mask_right: torch.Tensor,
    conf_right: torch.Tensor,
    *,
    swap_prob: float = config.NOISE_HAND_SWAP_PROB,
    swap_len_min: int = config.NOISE_HAND_SWAP_LEN_MIN,
    swap_len_max: int = config.NOISE_HAND_SWAP_LEN_MAX,
    single_hand_prob: float = config.NOISE_HAND_SWAP_SINGLE_PROB,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    在短片段上制造 HaMeR 左右手身份错误。

    两种模式（按 ``single_hand_prob`` 抽样）:

    1. **单手错挂**：只保留一侧真实观测，却挂到错误通道（更贴近画面里只有一只手）；
    2. **整段互换**：左右 ``R_obs/mask/conf`` 对调。

    身份错误时保持较高 ``conf``（检测本身可能仍自信），迫使模型学会不完全盲信侧别。

    Returns:
        ``R_l, mask_l, conf_l, dt_l, R_r, mask_r, conf_r, dt_r``
    """
    if R_left.shape != R_right.shape:
        raise ValueError("left/right observation shapes must match")
    count = R_left.shape[0]
    device, dtype = R_left.device, R_left.dtype

    def _rand(shape):
        if generator is None:
            return torch.rand(shape, device=device, dtype=dtype)
        return torch.rand(shape, device=device, dtype=dtype, generator=generator)

    def _randint(low, high):
        if generator is None:
            return int(torch.randint(low, high + 1, (1,)).item())
        return int(torch.randint(low, high + 1, (1,), generator=generator).item())

    R_l = R_left.clone()
    R_r = R_right.clone()
    mask_l = mask_left.clone()
    mask_r = mask_right.clone()
    conf_l = conf_left.clone()
    conf_r = conf_right.clone()
    eye = torch.eye(3, device=device, dtype=dtype)

    t = 0
    while t < count:
        if float(_rand((1,)).item()) < swap_prob:
            end = min(count, t + max(1, _randint(swap_len_min, swap_len_max)))
            sl = slice(t, end)
            if float(_rand((1,)).item()) < single_hand_prob:
                # 优先选当前片段里仍可见的一侧作为“画面里那只手”
                left_visible = bool((mask_l[sl] > 0.5).any())
                right_visible = bool((mask_r[sl] > 0.5).any())
                if left_visible and right_visible:
                    source_is_left = float(_rand((1,)).item()) < 0.5
                elif left_visible:
                    source_is_left = True
                elif right_visible:
                    source_is_left = False
                else:
                    t = end
                    continue
                if source_is_left:
                    src_R, src_mask, src_conf = R_l[sl].clone(), mask_l[sl].clone(), conf_l[sl].clone()
                else:
                    src_R, src_mask, src_conf = R_r[sl].clone(), mask_r[sl].clone(), conf_r[sl].clone()
                # 清空两侧后，把源观测挂到错误侧
                R_l[sl] = eye
                R_r[sl] = eye
                mask_l[sl] = 0.0
                mask_r[sl] = 0.0
                conf_l[sl] = 0.0
                conf_r[sl] = 0.0
                if source_is_left:
                    R_r[sl] = src_R
                    mask_r[sl] = src_mask
                    conf_r[sl] = src_conf
                else:
                    R_l[sl] = src_R
                    mask_l[sl] = src_mask
                    conf_l[sl] = src_conf
            else:
                R_l[sl], R_r[sl] = R_r[sl].clone(), R_l[sl].clone()
                mask_l[sl], mask_r[sl] = mask_r[sl].clone(), mask_l[sl].clone()
                conf_l[sl], conf_r[sl] = conf_r[sl].clone(), conf_l[sl].clone()
            t = end
        else:
            t += 1

    dt_l = _time_since_last_observation(mask_l)
    dt_r = _time_since_last_observation(mask_r)
    return R_l, mask_l, conf_l, dt_l, R_r, mask_r, conf_r, dt_r
