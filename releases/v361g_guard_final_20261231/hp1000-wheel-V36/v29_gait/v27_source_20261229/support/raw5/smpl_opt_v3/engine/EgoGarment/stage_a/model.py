"""时序不确定性感知残差适配器（阶段 A）。"""
from __future__ import annotations

import torch
import torch.nn as nn

from . import config
from .so3 import r6d_to_rotation_matrix

# 6D 表示下的单位旋转
IDENTITY_R6D = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)


class TemporalResidualAdapter(nn.Module):
    """
    两层因果 GRU：输入窗口特征，输出全身（除足部）局部旋转的 6D 残差与不确定性。

    残差头零权重 + 单位 6D 偏置，保证训练起点 ``R_delta = I``（严格退回 FGP base）。
    """

    def __init__(
        self,
        n_context_joints: int = len(config.CONTEXT_JOINTS),
        hidden_dim: int = config.HIDDEN_DIM,
        n_layers: int = config.GRU_LAYERS,
        dropout: float = config.DROPOUT,
        n_corrected: int = len(config.CORRECTED_JOINTS),
        n_obs: int = len(config.OBS_JOINTS),
    ):
        super().__init__()
        self.n_corrected = n_corrected
        self.n_obs = n_obs
        # base_r6d + n_obs*(e3 + mask1 + conf1 + dt1)
        in_dim = n_context_joints * 6 + n_obs * (3 + 1 + 1 + 1)
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_dim, n_corrected * 6)
        self.gate_head = nn.Linear(hidden_dim, n_corrected)
        self.unc_head = nn.Linear(hidden_dim, n_corrected)
        # 每个关节自行学习三路观测（头 / 左腕 / 右腕）对其可信度的贡献
        self.gate_obs_w = nn.Parameter(
            torch.full((n_corrected, n_obs), float(config.GATE_OBS_W_INIT) / n_obs)
        )
        self.register_buffer("identity_r6d", torch.tensor(IDENTITY_R6D), persistent=False)

        nn.init.zeros_(self.head.weight)
        with torch.no_grad():
            self.head.bias.copy_(torch.tensor(IDENTITY_R6D).repeat(n_corrected))
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, float(config.GATE_BIAS_INIT))
        nn.init.zeros_(self.unc_head.weight)
        nn.init.constant_(self.unc_head.bias, -1.0)

    def build_features(self, batch: dict) -> torch.Tensor:
        """
        拼接窗口特征。

        Args:
            batch: DataLoader 字典，各张量含 batch 维
        Returns:
            ``[B, L, F]``
        """

        def _side(prefix_e, prefix_m, prefix_c, prefix_d):
            return torch.cat(
                [
                    batch[prefix_e],
                    batch[prefix_m].unsqueeze(-1),
                    batch[prefix_c].unsqueeze(-1),
                    batch[prefix_d].unsqueeze(-1),
                ],
                dim=-1,
            )

        feats = torch.cat(
            [
                batch["base_r6d"],
                _side("e_hand_l", "mask_l", "conf_l", "dt_l"),
                _side("e_hand_r", "mask_r", "conf_r", "dt_r"),
                _side("e_head", "mask_h", "conf_h", "dt_h"),
            ],
            dim=-1,
        )
        return feats

    def gate_observations(self, batch: dict) -> torch.Tensor:
        """
        门控用的观测质量通道，列数须与 ``gate_obs_w`` 的第二维一致。

        Returns:
            ``[B, L, n_obs]``
        """
        return torch.stack(
            [
                batch["mask_h"] * batch["conf_h"],
                batch["mask_l"] * batch["conf_l"],
                batch["mask_r"] * batch["conf_r"],
            ],
            dim=-1,
        )

    def forward(self, batch: dict) -> dict:
        """
        Returns:
            ``R_delta [B,L,J,3,3]``（门控后的局部旋转残差）、``gate [B,L,J]``、
            ``log_sigma [B,L,J]``

        ``R_delta`` 已含门控，融合时直接 ``R_fused = R_base @ R_delta``。
        门控在 6D 空间向单位阵收缩后再做 Gram-Schmidt，
        整条路径不含 ``Log``，避免切空间监督与 SO(3) 度量不一致。
        """
        x = self.build_features(batch)
        h = self.input_proj(x)
        h, _ = self.gru(h)
        B, L = h.shape[0], h.shape[1]
        J = self.n_corrected

        raw6 = self.head(h).reshape(B, L, J, 6)

        # 门控只反映观测质量与时序状态，不复用不确定性 sigma
        obs = self.gate_observations(batch)
        gate = torch.sigmoid(self.gate_head(h) + obs @ self.gate_obs_w.t())

        g = gate.unsqueeze(-1)
        blended6 = g * raw6 + (1.0 - g) * self.identity_r6d
        R_delta = r6d_to_rotation_matrix(blended6)

        # sigma 只用于异方差 NLL
        log_sigma = self.unc_head(h).clamp(-4.0, 2.0)
        return {
            "R_delta": R_delta,
            "delta_r6d": raw6,
            "gate": gate,
            "log_sigma": log_sigma,
            "sigma": log_sigma.exp(),
        }
