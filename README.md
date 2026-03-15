<h1 align="center">基于 IVW 的 RTK 抗差系统</h1>

<h3 align="center">Robust RTK Positioning System based on Inverse Variance Weighting and RL</h3>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.8+-blue.svg?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/RL-Stable%20Baselines3-purple?style=for-the-badge" alt="SB3">
  <img src="https://img.shields.io/badge/Config-Hydra-orange?style=for-the-badge" alt="Hydra">
</p>

## 📖 项目简介 (Introduction)

本项目为国家自然科学基金（No. 62320106008）资助项目，由北斗 PNT 实验室与测绘院合作开发。项目针对 RTK（实时动态定位）在城市峡谷、林荫等恶劣观测环境下的周跳与失锁问题，设计了一套结合强化学习（RL）与逆方差加权（IVW）机制的智能抗差滤波系统，旨在保障高精度定位序列的连续性与可靠性。

### ✨ 项目亮点 (Project Highlights)

#### 🛠 工程架构层面 (Engineering)

- **配置驱动与双轨抗差管线**：全面接入 Hydra 框架解耦算法逻辑（通过 `main.yaml` 与 `model.yaml` 控制）。底层 `step` 方法支持通过配置参数 `rtk_resist_method` 在标准 `KF` 与自研 `IVW` 抗差算法之间进行热切换与对照实验。
- **高并发异步评估机制**：为了突破长序列轨迹推演的 I/O 阻塞，在多进程（SubprocVecEnv）评估阶段引入了基于队列的批量异步写回机制（`_emit_pending_if_needed`），并配合反馈循环（`_update_history_feedback`）将上一时刻的抗差修正结果反哺给下一时刻的观测，形成闭环。
- **无副作用的数据流上下文**：摒弃传统的字典或对象属性原地修改，深度应用 `dataclass` + `replace` 模式维护 RL 环境的步进状态（如 `_record_best_state_ref` 中的原子化更新），从内存级别阻断了时序差分中的脏数据污染。

#### 🧠 核心算法层面 (Algorithm)

- **高置信度锚点快照机制 (`_record_best_state_ref`)**：设计了苛刻的“连续高质量解状态”监控逻辑。当 RTK 处于 Fixed 解状态（`solv_stat == 0`）且连续保持 150 个历元时，系统会自动捕捉并快照当前的极优状态作为基准参考（`best_state_ref` 与 `accumulated_weight_ref`），为后续的抗差退化提供“锚点”。
- **层级化 IVW 降级抗差策略 (`_RL4IVW`)**：在环境 `step` 的核心处理中，当检测到当前观测无效（如坐标漂移/NaN）或 RTK 解状态发生退化（如降级为 Float 或单点定位 `cur_stat > rtk_valid_level`）时，系统将主动拦截异常观测。优先回滚至此前建立的 `best_state_ref` 锚点；若锚点不存在，则退而求其次使用历史相对最优解 `best_state`。结合强化学习动态输出的累积权重（`accumulated_weight`），有效吸收观测毛刺，防止轨迹飞点。

------

## 🏗 项目结构与数据流 (Architecture & File Tree)

### 代码层级流转架构图 (Architecture Data Flow)

Plaintext

```
 ┌───────────────────────────────────────────────────────────────┐
 │               [Hydra Configuration] (conf/)                   │
 │        (main.yaml, model.yaml, test_for_episode.yaml)         │
 └──────────────────────────────┬────────────────────────────────┘
                                │ (Config Injection)
                                ▼
 ┌───────────────────────────────────────────────────────────────┐
 │               [Main Interface] (src/main/main.py)             │
 │         (Trainer / Tester / Multiprocessing Pipeline)         │
 └───────┬───────────────────────────────────────────────┬───────┘
         │                                               │
         ▼ (Data Parsing & Preprocessing)                ▼ (Action / State Loop)
 ┌───────────────┐                             ┌─────────────────┐
 │               │  (States / Dones / Info)    │                 │
 │ [DataPipeline]│ ◄─────────────────────────► │  [RL & Env]     │
 │(data_pipeline)│                             │                 │
 │               │                             └────────┬────────┘
 └───────┬───────┘                                      │
         │                                     ┌────────┴────────┐
         │                                     ▼                 ▼
 ┌───────▼───────┐                        ┌─────────┐       ┌─────────┐
 │               │                        │         │       │ [Env]   │
 │    [Utils]    │                        │  [PPO]  │ ◄───► │(FDESKF) │
 │(Math / GNSS)  │                        │ (Agent) │       │_RL4IVW/ │
 │               │                        │         │       │_RL4KF   │
 └───────────────┘                        └─────────┘       └─────────┘
```

### 文件结构图 (File Tree)

Plaintext

```
RTK_KF_Cehuiyuan/
├── conf/                             # Hydra 配置文件根目录
│   ├── config.yaml                   # 顶层全局控制配置
│   ├── main/
│   │   └── main.yaml                 # 运行模式控制 (Train/Test/Tuning)
│   ├── model/
│   │   ├── model.yaml                # 强化学习 Agent 网络架构与环境静态参数
│   │   └── test_for_slice.yaml       # 测试环境切片参数
│   └── data_pipeline/
│       ├── test_for_episode.yaml     # 整条轨迹数据加载流配置
│       └── test_for_slice.yaml       # 切片数据加载流配置
├── res/                              # 历史参照与独立工具脚本
│   ├── gnss_processor.py
│   ├── gnss_processor_cssr_long.py
│   ├── losfeature_funcs.py
│   └── test.py
├── src/                              # 核心源码目录
│   ├── main/
│   │   └── main.py                   # 启动入口与多态调度管道
│   ├── model/
│   │   ├── model/
│   │   │   └── PPO.py                # 深度定制的 PPO 智能体
│   │   └── env/
│   │       └── FDESKF.py             # 核心强化学习交互环境 (内含 IVW/KF 双轨逻辑)
│   ├── data_pipeline/
│   │   └── data_pipeline.py          # GNSS 特征构造与加载管线
│   └── utils/
│       ├── funcs/                    # 项目定制工具库
│       ├── gnss_lib/                 # 卫星解算及坐标转换基础库
│       ├── optuna_for_KF.py          # 自动化调参脚本
│       ├── package.py
│       └── zzx_utils.py              # 并发、日志与退火调度通用组件
├── README.md                         # 项目说明文档
└── LICENSE
```

---

## 🚀 快速上手 (Quick Start)

### 1. 环境准备 (Environment Setup)
推荐使用 Conda 构建隔离环境。项目已经在实验室指定的服务器环境完成了测试与验证：
```bash
# 激活实验室指定的 conda 环境
conda activate /mnt/sdb/dingweizu/zhuangzx/envs/SD2022

# 或在新的环境中安装依赖
pip install -r requirements.txt
```

### 2. 运行与验证 (Execution)

项目的核心启动开关收敛于 `conf/main/main.yaml` 中的 `switch` 节点。**目前系统主要运行于 `test` 模式，用于验证纯静态锚点 + IVW 算法的抗差效能**（后续将逐步开放 PPO 的联合调节功能）。

**单卡前台调试 (Single-GPU Debugging):**

Bash

```
python src/main/main.py gpu_id=5
```

**多卡并行环境测试 (Multi-GPU Evaluation):** 利用内置的多并发脚本，一键拉起不同环境配置的联合评估：

Bash

```
nohup bash VecMode_Train_Script.sh -g "0 1 2 3 4 5 6" > run_all.log 2>&1 &
tail -f run_all.log
```

------

## ⚙️ 配置驱动说明 (Configuration Guide)

系统全面基于 Hydra 框架进行参数解耦。对于当前的 IVW 抗差评测，主要关注以下几个层级的配置文件。

### 1. 顶层全局控制与异步机制: `config.yaml`

定义了工程的根路径映射以及突破 I/O 阻塞的多进程聚合参数。

- **全局参数**:
  - `envmod`: 环境类实例化开关，当前指定为专门针对测绘院项目定制的 `FDESKF_CeHuiYuan`。
  - `result_type`: 核心对齐的指标，如 `3D_RMSE`。
- **多进程聚合参数 (核心提速机制)**:
  - 针对 `SubprocEnv` 多线程模型，将 `start_method` 设为 `fork`。
  - `flush_interval` (32) 与 `agg_batch_size` (512)：设置了子进程缓存发送与主线程守护队列的批量吞吐大小，显著减少了高并发写入时的进程锁开销。
  - `extend_col` / `target_col`: 定义了在评估结束时，需要写回到 DataFrame 中的特征字段列名（如保存各种预测的 `XEcefMeters_rtk`, `X_RLpredict`, 以及解状态信息 `solution_stat`）。

### 2. 运行生命周期控制: `main/main.yaml`

统筹当前运行实例的测试模式与抗差消融实验变量。目前主要关注 **test** 域。

- **`switch.test` 开启时的核心测试参数**:
  - `rtk_resist_method`: 算法核心切换开关。可选 `IVW`（逆方差加权抗差，当前主力）或 `KF`（标准卡尔曼滤波对比组）。
  - `rtk_valid_point_test` / `rtk_valid_level`: 用于控制测试时的解状态边界（例如 `rtk_valid_level: 2` 结合 `Mode1` 等，用于定义需要过滤的固定解/浮点解/单点解等层级）。
  - `test_type_list`: 指定投喂的测试轨迹，支持多场景联合（如 `trip_canyon`, `trip_forest`）。
  - `method_mode`: 指定测试数据切片的异步流转方式，当前设为 `async_episode` 以最大化测评效率。

### 3. 环境边界与物理标尺: `model/model.yaml`

此文件中的 `env_params` 定义了真实物理世界中，抗差系统判断是否“降级”的严格红线。

- **核心物理界限配置**:
  - **解状态距离红线 (`DIST_THRES`)**: 极为关键的退化判断阈值矩阵。
    - `0` (Fixed 解状态): 容忍门限极严（`7m`）。
    - `1` (Float 解状态): 容忍门限放宽（`14m`）。
    - `2/3` (Diff/Single 解状态): 直接视为失效（配置为 `1e4`，强行触发 IVW 介入）。
  - **场景级固定解判决 (`rtk_fixed_thres`)**: 针对不同场景（`forest`: 4m, `overpass`: 0.38m）定义了能够认定为“优质 Fixed 锚点”的严苛误差阈值。
  - **熔断红线 (`sniper_line_rtk`)**: 若 RTK 飘出这些红线（例如 `canyon: 1495.56`），将强制认为当前观测彻底损坏，直接启动熔断或深度回滚。

---

## 🧠 核心算法架构深度解析 (Algorithm Architecture)

本项目的设计哲学是**“工程底座面向并发，算法逻辑面向解耦”**。系统以 Hydra 和 Gym 规范为基础，构建了可热插拔的抗差滤波测试平台。当前版本主打基于专家规则的“高置信度锚点 + IVW 逆方差加权”纯静态抗差，同时为未来的强化学习（PPO）自适应调节预留了完整的接口。

### 1. Env 环境核心：IVW 动态锚点抗差机制 (`FDESKF.py`)

强化学习环境（`FDESKF_CeHuiYuan`）的 `step` 方法构成了抗差系统的“心脏”，处理从观测输入到状态推演的完整闭环：

* **核心推演管线 (`step` 状态机)**:
  抛弃了易造成时序污染的变量复写，全程通过不可变对象 `MyDataClass` (dc) 进行上下文传递。数据流经：动作解析 -> 观测/真值提取 -> 噪声矩阵 $R$ 计算 -> **抗差分支路由** (`KF` 或 `IVW`) -> 最优状态快照 -> 队列异步回写 -> 奖励计算 -> 反馈循环 (`_update_history_feedback`)。这种严格的流式处理确保了 $T+1$ 时刻的预测必定基于 $T$ 时刻经抗差修正后的安全状态。

* **高置信度锚点快照 (`_record_best_state_ref`)**:
  一种苛刻的“优质基准”截留机制。系统会实时监控 RTK 解状态（`solv_stat`）。只有当 RTK 处于 Fixed 状态（固定解 `0`），且**连续稳定保持 150 个历元**时，系统才会将其判定为“绝对安全”，并快照当前的极优状态（`best_state_ref`）、协方差（`best_state_P_ref`）与累积权重（`accumulated_weight_ref`）作为后续抗差的“历史锚点”。

* **IVW 降级与拦截策略 (`_RL4IVW`)**:
  取代了传统的盲目滤波，该模块充当了恶劣路况（峡谷、林荫）下的“守门员”。
  * **门限校验**: 针对不同解状态应用不同的距离红线（通过配置 `DIST_THRES`，如 Fixed 容忍 7m，Float 容忍 14m）。一旦观测出现 NaN、欧氏范数失效，或解状态严重退化（`cur_stat > rtk_valid_level`，如掉为差分解或单点解），立即触发拦截。
  * **层级回滚**: 观测失效时，系统首先尝试回滚至上文建立的 `best_state_ref` 锚点；若锚点未建立，则退化使用历史一般最优解 `best_state`。结合逆方差权重（`accumulated_weight`）对观测进行平滑，强制压制由多径效应和频繁周跳引起的轨迹“飞点”。

### 2. PPO 模型与扩展：面向未来的动态寻优 (`PPO.py`)

虽然当前测试主力为确定性的 IVW 算法以保障工程落地的绝对稳定性，但系统的架构深度支持强化学习闭环：

* **预置的 Recurrent PPO 框架**:
  定制的 PPO 智能体搭载了 `MultiInputLstmPolicy`，天生具备处理 GNSS 序列时序依赖的能力。
* **自适应 $R$ 与 $Q$ 调节蓝图**:
  预留了连续动作空间 `[-1, 1]` 接口。未来计划激活 PPO，使其通过观测 GNSS 卫星几何特征矩阵（伪距残差、高度角、方位角等），动态输出卡尔曼滤波中测量噪声 $R$ 与过程噪声 $Q$ 的缩放乘数（Scaling Factors），从而将现在的“被动阈值拦截（IVW）”升级为“主动自适应预测（RL4KF）”。

### 3. Main 接口与并发底座：高吞吐量测评 (`main.py`)

为主流的大规模路测数据验证提供了工业级的调度管道：

* **多态运行管线**:
  基于 `switch` 配置，无缝切换 `Trainer`, `Tester`, `Tuner`（Optuna 超参搜索）逻辑。
* **多进程异步切块评估 (`async_episode`)**:
  传统的循环验证在处理数十万行轨迹时极度低效。`main.py` 调度底层的 `SubprocVecEnv` 以 `fork` 模式拉起多核并行环境。
  * 各个独立环境在推演完一个片段（默认 `flush_interval: 32`）后，不再阻塞等待主进程，而是将计算出的预测坐标、解状态等结果放入 `JoinableQueue` 队列。
  * 主干守护线程按 `agg_batch_size: 512` 从队列批量消费，并通过 `CHUNK_SIZE: 2048` 对 `pandas.DataFrame` 进行分块原子覆写（In-place chunk update）。
  * **收益**: 使得跨路段、长周期的 RTK 全局仿真测试能够在几分钟内完成，极大地加速了算法迭代周期。
