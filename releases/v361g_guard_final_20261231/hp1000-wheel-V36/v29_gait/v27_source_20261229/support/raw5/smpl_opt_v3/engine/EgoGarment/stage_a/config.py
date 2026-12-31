"""阶段 A：时序 head/wrist 残差适配器的默认配置。"""
from __future__ import annotations

import os

_STAGE_A_ROOT = os.path.dirname(os.path.abspath(__file__))
_EGOGARMENT_ROOT = os.path.dirname(os.path.dirname(_STAGE_A_ROOT))
_FGP_ROOT = os.path.join(_EGOGARMENT_ROOT, "FGP")

# 数据
DATA_ROOT = r"C:\Users\15482\Desktop\ClothData\10IMU\train"
DENOISED_ACC_NAME = "acc_denoised_10_U100hL7.07h_residual.pt"
DENOISED_ROT_NAME = "rot_denoised_10_U100hL7.07h_residual.pt"
POSE_GT_NAME = "pose.pt"
POSE_BASE_NAME = "pose_base_lip.pt"
TRAN_NAME = "tran.pt"
# AMASS 预计算关节位置；GT 来自 AMASS_10/joint.pt，base 在 prepare 时一次性落盘。
JOINT_GT_NAME = "joint.pt"
JOINT_BASE_NAME = "joint_base_lip.pt"

# FGP / LIP
FGP_ROOT = _FGP_ROOT
LIP_CHECKPOINT = os.path.join(
    _FGP_ROOT, "checkpoints", "LIP", "LIP_10_real_denoised_7.07_10imu_10.pth"
)
# 也可指向 LIPN 同权重（已与 FGP 副本验证一致）:
# LIP_CHECKPOINT = r"C:\Users\15482\Desktop\baseline\LIPN\checkpoint\LIP_10_real_denoised_7.07_10imu\LIP_10_real_denoised_7.07_10imu_10.pth"
SMPL_MODEL = os.path.join(_FGP_ROOT, "models", "SMPL_male.pkl")
LIP_IMU_NUM = 10
LIP_ACC_SCALE = 30.0
LIP_NUM_JOINTS = 24

# 关节索引（SMPL）
JOINT_HEAD = 15
JOINT_L_WRIST = 20
JOINT_R_WRIST = 21
JOINT_L_ELBOW = 18
JOINT_R_ELBOW = 19
JOINT_L_SHOULDER = 16
JOINT_R_SHOULDER = 17
JOINT_NECK = 12
# 下肢：髋、膝、踝、脚。由 IMU 与接地约束主导，视觉完全看不到，交给 base
LOWER_BODY_JOINTS = (1, 2, 4, 5, 7, 8, 10, 11)
# 残差目标：上半身，共 16 个关节（根 + 三段脊柱 + 颈头 + 双侧锁骨/肩/肘/腕/手）。
# 脊柱必须包含：它是上肢整条运动链的父节点，其误差会原样累积到末端。
CORRECTED_JOINTS = tuple(j for j in range(LIP_NUM_JOINTS) if j not in LOWER_BODY_JOINTS)
# 上下文特征用全部 24 个关节的 base 旋转
CONTEXT_JOINTS = tuple(range(LIP_NUM_JOINTS))
# 视觉观测对应的关节（头 + 双腕），顺序与 mask/conf 的拼接顺序一致
OBS_JOINTS = (JOINT_HEAD, JOINT_L_WRIST, JOINT_R_WRIST)
# 日志里单独跟踪的关键关节
REPORT_JOINTS = (
    ("head", JOINT_HEAD),
    ("lwrist", JOINT_L_WRIST),
    ("rwrist", JOINT_R_WRIST),
    ("lelbow", JOINT_L_ELBOW),
    ("relbow", JOINT_R_ELBOW),
    ("pelvis", 0),
)

# 窗口
WINDOW_LEN = 30
TRAIN_STRIDE = 15
EVAL_STRIDE = 30
FPS = 30.0

# 合成观测噪声（HaMeR 风格，阶段 A 简化版）
NOISE_JITTER_STD_RAD = 0.12
# 在逐帧白噪声外叠加 AR(1) 相关扰动，模拟 HaMeR 连续帧漂移
NOISE_CORRELATED_JITTER_STD_RAD = 0.10
NOISE_CORRELATED_JITTER_RHO = 0.85
# 短时 burst 模拟检测框/手根估计不稳定；完整 SO(3) conf 会同步降低其可信度
NOISE_BURST_PROB = 0.04
NOISE_BURST_STD_RAD = 0.35
NOISE_BURST_LEN_MIN = 2
NOISE_BURST_LEN_MAX = 5
NOISE_BIAS_STD_RAD = 0.20
NOISE_BIAS_LEN_MIN = 5
NOISE_BIAS_LEN_MAX = 40
NOISE_FLIP_PROB = 0.005
NOISE_DROP_PROB = 0.08
NOISE_DROP_LEN_MIN = 3
NOISE_DROP_LEN_MAX = 45
NOISE_HEAD_JITTER_STD_RAD = 0.08
# 相邻新鲜观测完整 SO(3) 测地角置信度标尺（度）；与真实 prepare 默认一致
NOISE_JUMP_REFERENCE_DEG = 60.0
# HaMeR 单手可见时偶发左右身份错误：短段互换 / 错挂到对侧
NOISE_HAND_SWAP_PROB = 0.04
NOISE_HAND_SWAP_LEN_MIN = 3
NOISE_HAND_SWAP_LEN_MAX = 12
# 发生错误时：0.55 概率「只保留一只手并挂到错误侧」，否则左右整段互换
NOISE_HAND_SWAP_SINGLE_PROB = 0.55

# 模型
HIDDEN_DIM = 256
GRU_LAYERS = 2
DROPOUT = 0.1
# 门控初值：观测齐全时 sigmoid(2.5-0.85)≈0.84，观测丢失时 sigmoid(-0.85)≈0.30（保留时序外推能力）
GATE_OBS_W_INIT = 2.5
GATE_BIAS_INIT = -0.85

# 训练
BATCH_SIZE = 64
EPOCHS = 40
LR = 3e-4
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 1.0
NUM_WORKERS = 0
VAL_SUBJECT_RATIO = 0.2
SEED = 42
DEVICE = "cuda"

# 主监督为局部旋转残差。时序项仍会计算记入日志，但不参与反传。
LAMBDA_ROT = 1.0
LAMBDA_GLOBAL = 0.0
LAMBDA_TEMPORAL = 0.0
TEMPORAL_MAX_ROT_RATIO = 1.0
TEMPORAL_WRIST_WEIGHT = 4.0
LAMBDA_UNC = 0.0

CKPT_DIR = os.path.join(_STAGE_A_ROOT, "checkpoints")
LOG_DIR = os.path.join(_STAGE_A_ROOT, "logs")
