# hp1000-wheel V36.1 | 自适应双目标定与原生 VI

## 2027-01-02 · Session 标定与多图 VI 修订（仅双目 + IMU）

优先使用本条 `Parameter/calibration_board.json` 的几何、摆放、站距与首角高度。几何不全或冲突不猜。仅有几何的 L 记录请准备授权的 `common/SMPL_L_20261230_2226/LSequence.csv`，离线副本设置 `HP_LSEQUENCE_CSV` 绝对路径。按记录 ID 唯一匹配，CSV 格长单位为毫米。平放只取脚跟中点到棋盘图案中心，竖放只取到墙面，允许正的非预设站距。旧双目标定中明确的摆放和对应距离可带告警使用。未确认的板位、人员冲突不能静默替代。原先只有几何的蓝衣 RAW 同样需要可靠登记。待核和首角高度假设写入 `board_binding`，检查 `route.json`。逐记录模式需匹配的外部 `record_stage.py` 和引擎。禁止复用旧断点。

原生 VI 保留各地图内部运动。每张新图首次有效位姿与前段末有效位姿临时重合，重访沿用既有变换；保留原生帧表、地图 ID 及断点。多图为 `warning_vi`，并非已完成跨图配准，不能据此计算跨断点速度、步长或全局漂移。融合仍为单次共享重力；以下历史测试不是本版验收结果。

## 2026-12-31 · V36.1g World 单次共享重力融合兼容版

本版以 `batch361g_world.zip` 为基线。请用新工作目录和运行标识。首次部署仍需原模型、引擎和环境。默认只做一次共享重力与漂移校正及融合，不按骨盆偏差重算。

- `code/fusion.py` 和 `v36_release/adapter/fusion.py` 仅对 `tpose_gravity_shortest_arc` 估计绕静态重力轴的缺失转角。输入为四个曝光间隔的陀螺积分和视觉相对旋转。每三个 2 秒时间块留出一个。默认 `apply=False`，即使验证通过也只记录诊断，不改写安装角或重建头部观测。诊断见 `head_imu_metadata.json` 的 `head_imu.motion_check`。继续使用已融合的 `--fresh` 数据将跳过此步骤。
- 后端 `v31_batch/process.py` 自动把稀疏地图写入 `final/smplh.npz`。`map_native_xyz` 是经 Atlas 和棋盘变换的原图，`map_camera_xyz` 是观测关键帧的相机局部点，`map_xyz` 是按人体拟合相机转回世界系的点。`map_source_frame` 是含标定前缀、从零开始的原始曝光序号。`map_point_index` 对应原始点表数据行，`map_uv` 保留原始观测像素。坐标单位为米。缺少点表时检查 `final/status.json` 的 `scene_map` 状态。原始 SLAM 文件和最初光心保留。
- 深度注册是独立的可选步骤。在 `hp1000-wheel-V36` 目录运行以下命令，其中第二个参数为相应会话的 processed 目录，输出必须使用新路径。

```bash
python -B v31_batch/scene_map.py "$BODY/final/smplh.npz" "$FRESH/processed/$SESSION" "$BODY/scene.npz"
```

`scene.npz` 中的 `scene_camera` 和 `map_ground_xyz` 配套使用，`map_point_index` 与人体结果一一对应。每 15 个曝光采样一次浮点双目深度，排除已用于地图点检验的观测帧。在足底 Y=0 的平地假设下，仅根据有连续证据的平面调整倾角与高度。`floor_weight` 表示局部支持权重，零权重保留人体相机。`floor_samples` 与 `floor_delta` 保存采样曝光号、旋转向量和高度残差。人体拟合、手部和原始相机不会被这一步改写。结果为按观测时刻注册的点云，未做全局 BA 或重跑 ORB。若两个时刻的视觉定位不相容，同一物体仍可能重影。楼梯、桌面遮挡、深度缺失等情况需要检查场景证据。

## 2026-12-31 · batch361g 重力校正实验版

基于 `batch361g_mount_joint.zip`。新增逻辑同时用于 `code/fusion.py` 和 `v36_release/adapter/fusion.py`。在 Stage A 前比较帽载 IMU 和 SLAM 参考的重力方向，按有效段与地图边界平滑 0.4 秒，将同一倾斜校正用于头部参考和可见腕部旋转。原始 SLAM 位姿、手部三维观测和指姿保持不变。头部后续仍使用引擎原有的全程漂移估计。

身体后端在原有低频 Yaw 和锁骨补偿前，检查融合骨盆与初始 LIP 的重力方向。两个阶段都在分歧 15° 以内保留输入，在 15° 到 35° 之间平滑增加校正，达到 35° 后恢复参考重力方向。LIP 本身的弯腰会保留。两个参考同向出错时仍可能残留倾斜。脚底 Y=0、先支撑后联合手部的顺序不变。

请使用独立输出目录和新的运行标识。从融合阶段前重新运行才能应用两项改动。对旧 `--fresh` 只会增加骨盆保护，旧手腕和头部观测中的误差仍会影响结果。此次实验复用了 SLAM、LIP、ViDiHand2、双目深度与设备标定，从帽载 IMU 开始重算融合与后端，未验证整套 RAW 调度或生产队列。外部模型和上游引擎沿用原部署。

正式入口是 `python -B v36_release/wheel36.py`。仅使用可信的本地模型、PT 文件和输入目录。不要将历史脚本当作本版入口。

## 交付范围

这是源码包，不是容器或模型包。包含 V36 调度、V32 高度诊断、V31 审计与断段、V29 支撑求解、V27 手部和身体模块、碰撞库源码、RAW 调用适配器以及回归工具。不含原始会话、人体结果、模型、编译产物、上游引擎、Python 环境、TSDF 和网页。蓝衣使用 `male_171`，有逐条体型和已确认板位的授权 NAS 录制使用 `record`。当前只提供男性 SMPL-H 模型适配；不支持的模型或未确认的板位不做默认替代。各会话共用参数。

## V36.1 前端

基线为 `hp1000-wheel-V36_20261229.zip`，SHA-256 `eb05b825f5257e3d7cd82913b878109d31947d43dda9b210e802e094d6b92c2f`。`adapter/v15` 的原始 12 个模块与 `adapter/scripts/calibrate_0912_device.py` 来自 `humanplus-ai/EgoGarment-Reconstruction` 的 `recon/v1.5-stereo-selection` 提交 `23163aadbd0da95d287d3064541ec6ee54b730c4`。V36.1 在 `adapter/adaptive.py` 中整合选参、检查与 VI 路由，本版另加 `vi_imu_stream.py`。未改 ORB-SLAM3 C++、FGP/LIP、体型、身体支撑与手部拟合参数。必须使用新工作目录及新 `--runtime-id`，不要沿用 V36 的断点。

- 每条录制根据棋盘评估原参数、保留内参重估外参、可用专业包的双眼排列和本场重标定。视角足够时按时间留出，原参数训练帧未知；不足时明确记录未独立切分。按尺度、极线误差和重投影误差排序，最终还要通过物理左右眼、正视差和独立自检。`stereo_selection.json` 记录候选及淘汰原因，`geometry.json` 记录胜者、原始与选定左眼、摘要和几何签名。只改工作目录。
- 只考虑清单绑定、匹配当前原始双目几何并通过校验的同条 VI 参数；重估双目后独立标定 VI。有限的半段旋转差单项 ≥1° 可带警告继续；半段时差必须 <3 ms，留出相对旋转 P95 必须 <1°，保留可观测性、激励、采样间隔、初始化、BA2 和最终分图一致性检查。中点平移仍是假设。跟踪使用深度 8 的有序预取，不抽帧。
- VI 观测不足、激励或独立验证未通过时可加密棋盘角点重试一次。强制使用原生双目 + IMU，不再回退纯双目。帽载 IMU 的内部间隔超过实测中位周期 1.5 倍时，六通道在实测端点间线性补点，不改原始文件。超过 100 ms 另计数。首尾不外推，仅允许排除一个无覆盖尾帧。重复且一致的样本去重，冲突拒绝。频率误差超过 5% 告警，超过 25% 拒绝。补点不能恢复真实缺失运动。
- `orbslam3/route.json` 和批次 `slam_route` 只允许 `policy=vi_only` 下的 `vi`、`warning_vi`。`slam_metadata.json` 的 `vi.input_audit` 记录实际补点，`imu_review` 和 `disconnected_native_maps` 可并存。告警使 `SUCCESS` 变为 `DEGRADED`，保留 `PARTIAL`。整段 IMU 缺失、覆盖不足、初始化或 BA2 未完成、无可用位姿等仍可失败。跟踪子进程失败保留 `orbslam3/vi_failure.json`，无成功路由，批次继续处理其他录制。

## V36 继承自上一版的改动

- 在相同工作进程内复用已经验证的体型、模型与 IMU，跳过颈头调整前不会被使用的一次全网格计算。缓存键为送进蒙皮函数的完整身体和手指旋转，缓存值为相对骨盆的局部足点、足底高度和碰撞状态。每次重加本帧根平移，姿态输入改变就重算对应批次，不复用世界坐标。不跨会话保留缓存。额外内存约 2.5 KiB/帧。
- 求解、手部、审计阶段共享已核验的模型。验证曝光序号、前缀、手部和标定文件摘要、原始曝光与深度时钟；拒绝在线临时轨迹。手拟合显存不足直接失败，保留已通过的准备阶段，不再浪费时间关掉拟合重算。
- 后端各步原子发布时增加 `status.sha256`，防止误用损坏的检查点；校验不提供对恶意篡改的认证。不得拿 V35 的目录给 V36 续跑。V36 也不会自动覆盖旧文件。
- 本机 RAW 和 NAS 前端在某阶段最终失败时，停止同一录制仍在运行的并行命令，记录首个失败原因，不取消其他录制。本机 RAW 保留已通过的阶段，NAS 前端失败后仍需换新目录。

## 安装

在 Linux 解压至可写的新目录，进入 `hp1000-wheel-V36`；重建用 NVIDIA GPU，C++17、OpenMP、Bash、flock。调度器用 Python 3.10+ 与 NumPy，后端用 `GAIT_PYTHON`。本次后端环境为 Python 3.11.16、NumPy 2.4.6、SciPy 1.17.1、PyTorch 2.14.1、h5py 3.16.0、smplx 0.1.28、OpenCV 4.11.0。其他环境应先用一条已知输入回归。以下路径为本机示例：

```bash
sha256sum -c --quiet SHA256SUMS
export GAIT_PYTHON=/home/jiajun/miniconda3_jiajun/envs/human2robot_jiajun/bin/python
base=/data/jiajun/runs/smpl_20261219
raw="$base/recovery/raw5/raw"
v24=/data/jiajun/runs/humanplus-wheel_20261224/hp1000-wheel/v24_raw5
bash v36_release/setup.sh "$base/v29_gait/v27_source_20261229/support/model.zip"
```

在其他机器将这些变量换成授权文件的实际位置。`setup.sh` 校验 ZIP 内部 `male/model.npz`，创建本包内的模型链接并编译 `regions.so`。它不下载模型，不替换不同的已有链接。`v29_gait/worker.sh` 有原服务器的额外 Python 搜索路径；异机应确保重建环境本身提供这些依赖。安装后不要移动模型或修改已用的代码目录。

## 从原片重建（默认）

```bash
python -B v36_release/wheel36.py "$PWD/out_raw" --raw "$raw" --v24 "$v24" \
  --runtime-id wheel-local-01 --device 0 --profile male_171 session_20260909_160259
```

输入是 `$raw/session_YYYYMMDD_HHMMSS`，需完整视频、IMU、T-pose、标定和时钟文件，见 `v32_quality/upstream.py` 的 `preflight`。强制使用 ORB-SLAM3 原生双目 + IMU，保留标定前缀，逐帧跟踪。即使 `--v24` 指向外部环境，双目标定与跟踪仍用包内适配器。专业包从引擎 `data/Pi*_stereo1_calibration` 读取；没有时仅使用其余候选。外部参数包变更须更换运行标识和工作目录。

异机没有原 `v24_raw5` 时，可将 `--v24` 指向包内 `v36_release/adapter`，先修改其 `env.sh` 中的外部 `gpu_hour_1222/env.sh` 路径并配置 `models/vidihand_v2/{projector,vdm}.safetensors`。还必须有匹配的 `recovery/raw5` 运行树或等价环境：`smpl_opt_v3/engine`、FGP/LIP、`v8_exact_1222`、`vidi_ik_v8`、ViDiHand2/MANO、原生 ORB-SLAM3 和词典、Foundation 深度及 `gpu_hour_1222/bin/depth.py`、底层库与相应授权权重。入口和环境变量见 `adapter/step.sh` 与 `adapter/env.sh`。未在无这些依赖的机器验证 RAW；不要只解压本包就启动整库。`package.py` 是原服务器打包工具，不是安装步骤。

## 已有完整上游时单跑后端

```bash
sessions=(session_20261023_141331 session_20261107_115027 session_20261026_165405 session_20260906_171642 session_20260909_160259)
python -B v36_release/wheel36.py "$PWD/out_body" --raw "$raw" --fresh "$v24/fresh" \
  --runtime-id wheel-local-01 --device 1,2 --profile male_171 "${sessions[@]}"
```

`--fresh` 需要 `processed/<会话>` 下的标定、SLAM、IMU、LIP、融合及完整米制深度和 `vidi/<会话>` 下的 `input.json`、`mano.npz`，仍读取 `--raw` 的时钟和传感器。此模式不重新选择 SLAM；必须提供本版 `geometry.json`、`orbslam3/route.json`、最终 VI 元数据和 IMU 审计，拒绝旧纯双目及缺少路由的结果。与 `--fresh` 互斥的 `--front-root` 可指向本版之前生成的前端目录，此时仍核对九阶段的依赖和产物。不要把单条轨迹或残缺上游目录当作 `--fresh`。

## 逐记录 NAS 模式

仅限已经配置好匹配的 `stage.py`、只读 NAS、授权白名单、环境脚本、运行库与 GPU 锁的厦大环境。不要公开包含录制参数或原始路径的工作目录。`bind` 核对原始眼序、授权、参数和体型；工作目录另存本场校验后的眼序。预检要求标定前缀至少 31 个实测头显 IMU 样本，保存 `vi_precheck.json`。仍须通过双目 QA 和人体 IMU 检查。板位不明、体型不支持、时钟异常仍停止。可设 `V36_PACKAGES_ROOT` 指向含专业标定子目录的授权路径。厦大原引擎未发现这些包，不能假定与本机候选集合相同。

```bash
src=$PWD
source /workspace/hp_v23/pilot/code/env.sh
cd "$src"
export GAIT_PYTHON="$PY" V27_EXTRA_PYTHONPATH="$B/site-extra"
bash v36_release/setup.sh "$LICENSED_MODEL_ZIP"
adapters="$src/v36_release/adapter"
"$PY" -Bu "$adapters/nas_front.py" "$RECORD_NUMBER" "$FRESH_DIR" "$LICENSED_MODEL_ZIP" &&
"$PY" -Bu "$adapters/v27_gpu.py" "$B/locks" body "$PY" -Bu "$src/v36_release/wheel36.py" \
  "$BODY_DIR" --raw "$FRESH_DIR/raw" --fresh "$FRESH_DIR" --profile record \
  --device inherited --runtime-id xmu-v36-01 "$SESSION"
```

`RECORD_NUMBER` 和 `SESSION` 对应同一授权记录，`LICENSED_MODEL_ZIP`、`FRESH_DIR`、`BODY_DIR` 使用绝对路径，前端要求新目录。NAS 前端子命令超时 28800 秒，GPU 排队上限 21600 秒，仅用许可列表 0/1/3，需同时取得两把锁且显存占用小于 512 MiB，深度另需独占写锁与空间余量。不要绕过占用锁。`--device inherited` 只接受调度器分配的一张 GPU 的 UUID。外部队列须导入新版 `nas_front.run` 并传新版适配器路径，旧调度不会执行新版选参。提供 `slot, scratch` 时由调用方持有锁到后端完成并管理独立 RAM 目录，需厦大现有 cgroup v1 计数器；不提供时使用磁盘。

NAS 前端是独立适配器，不是下述本机九阶段断点调度。`failed.json` 指向首个失败阶段的日志；没有 `ready.json` 不交后端。NAS 前端失败后用新的目录重试；成功后可仅重跑后端。原始文件和上游代码仍须保持可访问。依赖 10 个有限的逐录制形状参数、标定参考、`clock.npy`、`input.json`、`profiles.json` 等，不支持从截断或稀疏深度冒充完整上游。标定和重建过程中不向 NAS 写入。

## 调度、恢复和结果

- `--device` 使用空闲卡编号列表，同一批次每卡同时处理一条，不对其他进程锁卡。先单卡小批试跑，确认 CPU、内存、磁盘和 I/O 再增卡。RAW 需要保存各阶段工作目录；`ready` 使用相对链接，不要只移动或清除单个阶段。
- IMU 后并发 LIP 和双目标定；之后并发 SLAM、安装标定及同一卡上依次执行的手部与全帧深度。对齐等待 SLAM 和安装标定，融合在所需输入完成后运行。后端每会话单进程加载，四阶段分别落盘。没有抽帧加速、降分辨率或减少拟合迭代。
- `--timeout` 默认 3600 秒，分别作用于每次前端命令和每条完整后端进程。超时终止对应进程组。相同输入和命令可重试，未完成阶段重新计算；已完成阶段校验通过则复用。输入路径、大小、时间戳、代码及阶段产物参与校验，并非哈希全部原片。外部环境、权重或引擎变更必须更新 `--runtime-id` 并换新输出目录。损坏、依赖变更和同会话并发写入均拒绝覆盖。
- 每轮有独立 `batch_*.jsonl` 和 `batch_*.review.jsonl`。单条失败记录 `stage`、`reason`，后续照跑；只要有 `FAILED` 就返回非零。`SUCCESS` 不等于没有复核事件；`DEGRADED` 可能为双小腿断采、缺可见手、支撑回退、VI 或板位告警或缺高度证据；`PARTIAL` 含无效跟踪帧。手拟合 OOM 不发布关闭拟合的替代结果。只消费批次清单中完成并符合业务要求的会话，不要按 NPZ 是否存在判断成功。
- `<会话>/final/smplh.npz` 是正式结果；仅使用 `tracking_valid`，跨帧计算还需 `edge`，禁止跨缺口或地图重置连接。`prepare/base.npz` 是中间结果；`audit/events.json` 列出断采、滑步、失跟、地图切换和高度不一致等复核事件；`height/height.npz` 为诊断，不回写人体或相机。
- 延续既有求解：保留骨盆低频 yaw 与锁骨补偿，旋转残差只分给颈和头，先支撑后手部重拟合，不可见段使用有条件的运动趋势。平地强约束是每个有效帧双脚合并的最低足底 Y=0，不是双脚同时贴地。不生成补步，不宣称已解决跳跃、台阶、滑步、安装漂移或丢帧。

## 2026-12-30 V36.1 本机开发验证（旧版，含现已移除的纯双目回退和 10 ms 拒绝策略）

- 清毛刺 `160259` 仅测试标定和完整 SLAM：保留内参、重估外参，236 个共同视角，RMS 0.135 px，极线 P95 0.098 px。VI 正式段跟踪 1676/1677，40 个失跟在前缀，另 1 个尾帧缺 IMU。未测人体后端。
- 拉窗帘 `171642` 从原片跑到 SMPL-H：原参数获选，半段旋转差 1.289°，半段时差 0.914 ms，双向留出 P95 最大 0.707°，`warning_vi`。前缀失跟 28 帧，正式段跟踪 2023/2024，末帧缺 IMU，人体有效 2014/2015，`PARTIAL`，另有 12 个滑步复核窗口。正式曝光时长 67.185 秒，墙钟 319.25 秒（4.75 倍，包含标定前缀计算）。另在独立工作区注入 IMU 预检拒绝，纯双目真实跟踪 3044/3044（含前缀）。未把故障注入当成自然失败。跟踪覆盖不是轨迹或人体精度。
- 以上为开发过程实测，打包时另固定了标定工具导入路径、依赖指纹和专业包列表。没有重跑厦大 2 小时批次，没有独立真值或盲测结论。可在配置好原始引擎的环境运行 `PYTHONPATH="$ENGINE:$PYTHONPATH" "$PY" -B v36_release/check_adaptive.py -v`，覆盖告警、复合拒绝、预取、异常隔离与摘要检查。

## 2026-12-29 原 V36 历史验证记录（非 V36.1）

固定上游，双卡，五条分别从头重建身体，不含原片前端。V35 已记录 151.33 秒，V36 最终代码 118.87 秒（少 21.4%），后端进程时间合计 230.73 秒；加入本机前端并行失败取消前的一轮为 114.88 秒。属于同机实测，不保证其他负载下相同比例。最终代码五条分别与 V35 对比，逐条 93 个非计时数组和审计事件完全一致，全部完成手拟合，24,482 / 24,583 帧有效；后端 20/20 阶段续跑命中，耗时 1.82 秒。没有独立真值，不据此宣称精度提升。以下来源为固定输入实际模式，并非重跑时主选传感器。

| 会话 | 分组 | 来源 | 状态 | 有效 / 总帧 |
|---|---|---|---|---:|
| 160259 清毛刺 | 开发 | IMU_STEREO | DEGRADED | 1425 / 1425 |
| 171642 拉窗帘 | 开发 | STEREO | SUCCESS | 2015 / 2015 |
| 165405 拼豆 | 非盲 | STEREO | SUCCESS | 6281 / 6281 |
| 141331 扫地 | 非盲 | STEREO | PARTIAL | 7444 / 7545 |
| 115027 拖地 | 非盲 | STEREO | DEGRADED | 7317 / 7317 |

最终代码另从清毛刺原片新跑：正式视频 55.694 秒，原生 IMU_STEREO，前端 383.17 秒，首次后端 21.89 秒，含调度与完整性复核单条共 407.49 秒（约 7.32 倍时长）。全帧深度 1,677 帧，有效人体 1,425 帧，双小腿缺采 122 帧，状态 DEGRADED。再次启动用时 5.17 秒，前端 9/9、后端 4/4 断点命中。V35 的 404.58 秒是分段相加；没有证据表明本轮原片总耗时缩短。独立重跑的多线程 SLAM 不保证逐位一致。

厦大扩展测试：8 条授权记录预检，4 条符合初步条件，另外 4 条模型不兼容。3 条实际读取并核对视频、IMU、体型与曝光轴。1 条标定 IMU 有两处间隔超过 10 ms（最大 33.216 ms），已验证预检会在 GPU 排队前拒绝；1 条补齐 T-pose 窗后整流视差中位仍为 -15.882 px，被双目 QA 拒绝。

另一条使用 V36 测试中的 NAS 调度版本运行，前缀预检另行通过。正式段 366.51 秒，已通过人体初始化、双目、稠密角点 VI、相机人体标定、世界对齐与 11,035 帧 ViDiHand2 时间轴校验。原生 IMU_STEREO 写入 12,055 帧，152 帧失跟均位于 1,021 帧标定前缀内；正式段 11,034 帧成功跟踪，另 1 个尾帧超出 IMU 覆盖。单地图，既未重置也未新建地图。打包前最后检查时仍在等待深度写锁，尚未验收融合与人体后端。另有本机模拟逐记录入口回归，不计作 NAS 成功。没有对整库可用率作估计。

故障注入覆盖了错误前缀、手部摘要、检查点元数据和主文件损坏、跨体型误用及缺失会话隔离。模拟 LIP、双目标定、VI、安装标定、手部和深度阶段分别失败，核实首错、同一录制并行进程组终止、已完成断点留存和其他录制不受影响。可在同一固定上游上复查数值结果：

```bash
python -B v36_release/regression.py "$base/v35_release/validation" "$PWD/out_body" "${sessions[@]}"
```
