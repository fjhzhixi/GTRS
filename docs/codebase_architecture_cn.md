# GTRS 代码库架构梳理（按模块）

本文从“数据 → 特征 → 模型 → 训练 → 仿真评测 → 工具链”的主链路整理代码结构，并补充每个模块的实现方式与关键入口。

## 1. 总体分层

- **Agent 层（`navsim/agents`）**：统一 Agent 抽象接口 + 各具体模型（GTRS-Dense / GTRS-Aug / DP / Transfuser 等）。
- **数据层（`navsim/common` + `navsim/planning/training`）**：场景筛选、日志加载、缓存读取、训练数据集封装。
- **训练层（`navsim/planning/script` + `navsim/planning/training`）**：Hydra 配置驱动，PyTorch Lightning 承载训练/验证/预测流程。
- **评测层（`navsim/evaluate` + `navsim/planning/simulation/planner/pdm_planner`）**：PDM 仿真器 + 评分器 + 交通参与者策略联合计算分数。
- **缓存层（`navsim/planning/metric_caching`）**：离线缓存评测所需中间结果，加速大规模评测。
- **可视化与配套工具（`navsim/visualization`, `scripts`, `docs`）**：运行脚本、可视化与文档说明。

---

## 2. Agent 模块（`navsim/agents`）

### 2.1 抽象基类：统一训练/推理契约

`AbstractAgent` 定义了整个项目的通用接口：
- `get_sensor_config()`：声明所需传感器输入。
- `get_feature_builders()` / `get_target_builders()`：声明训练样本构建器。
- `forward()`：模型前向。
- `compute_trajectory()`：统一推理路径（构建特征 → 前向 → 产出轨迹）。
- `compute_loss()` 与 `get_optimizers()`：训练闭环。

这使训练脚本和评测脚本可以无差别切换不同 Agent。

### 2.2 GTRS-Dense（`navsim/agents/gtrs_dense`）

核心实现集中在 `gtrs_agent.py`：
- 通过 `HydraModel` 承载主干网络。
- 通过 `HydraFeatureBuilder` / `HydraTargetBuilder` 构建输入输出。
- `compute_loss()` 中将轨迹 IMI 监督和多项 PDM 相关指标（碰撞、可行驶区域、进度、车道保持等）联合优化。

从实现上看，它是“轨迹候选 + 多指标打分约束”的联合学习方案。

### 2.3 GTRS-Aug（`navsim/agents/gtrs_aug`）

`gtrs_aug_agent.py` 将“教师-学生 + 增强一致性”纳入训练：
- 使用 `AugMetaArch` 组合 teacher / student 模型。
- 支持离线增强（旋转、mask 等）和多视图 student 训练。
- `compute_loss()` 同时计算原始视角与增强视角损失并做聚合。

本质是通过增强分布扩展，提高轨迹评分模型的鲁棒性。

### 2.4 其他 Agent

- `dp/`：Diffusion Policy 轨迹生成范式。
- `transfuser/`：Transfuser 架构适配。
- `ego_status_mlp_agent.py` / `constant_velocity_agent.py` / `human_agent.py`：基线或规则策略。

这些实现都复用 `AbstractAgent` 契约，能直接接入统一训练和评测脚本。

### 2.5 Model 层的具体实现方式（补充）

这一层可理解为“**视觉主干 + 时序/融合模块 + 轨迹/评分头**”三段式。

#### GTRS-Dense 的模型落地（`navsim/agents/gtrs_dense/hydra_model.py`）

- **主干提特征**：`HydraBackbone` 提取多相机图像特征，再通过 `1x1 Conv` (`downscale_layer`) 对齐到 `tf_d_model` 维度。
- **状态融合**：ego status 经 `Linear` 编码后，与图像 token 一起作为条件输入。
- **token 化与位置编码**：`_keyval_embedding` 为图像网格 token 注入可学习位置嵌入。
- **轨迹头（HydraTrajHead）**：
  - 以 Transformer Decoder 建模轨迹候选与上下文关系；
  - 内置离散轨迹 vocab（`vocab_path`）；
  - 同时输出 `trajectory` 与多项 PDM 指标相关 logits（如 `imi`、collision/compliance/progress 等）。

简化理解：Dense 模型不是单一回归轨迹，而是“基于轨迹词表打分 + 多目标联合预测”。

#### GTRS-Aug 的模型落地（`navsim/agents/gtrs_aug/*`）

- **单模型结构**：`gtrs_aug/hydra_model.py` 与 Dense 类似，仍是 backbone + trajectory head，但增加增强训练所需的 token/特征输出（如 patch/class token、mask 支持）。
- **教师-学生外壳**：`aug_meta_arch.py` 通过 `AugMetaArch` 封装 teacher/student：
  - teacher 默认无梯度，仅提供稳定软目标；
  - student 接收原图 + 旋转/遮挡等增强视图；
  - 支持 EMA 更新 teacher 参数，保持 teacher 预测平滑。
- **多阶段细化（可选）**：在部分配置下，先由 trajectory head 产生粗轨迹，再用 refinement head 做偏移修正。

简化理解：Aug 版本在 Dense 的预测头之上，叠加了“自蒸馏 + 数据增强一致性”训练机制。

#### DP（Diffusion Policy）模型落地（`navsim/agents/dp/dp_model.py`）

- **条件扩散头（DPHead）**：用 `DDPMScheduler` 和扩散 Transformer 逐步去噪生成轨迹 proposal。
- **表示方式**：训练中常将轨迹转换为增量/归一化形式（`diff_traj`），推理后再累计还原（`cumsum_traj`）。
- **输出形式**：推理阶段一次可生成多条 proposal（`num_proposals`），供后续评分或重排。

简化理解：DP 偏“生成式候选器”；GTRS-Dense/Aug 偏“候选打分器 + 多指标约束器”。

#### Model 层与 Loss/评测层的耦合点

- 模型头部输出字段（如 `trajectory`, `imi`, 各 compliance logits）会被 `gtrs_agent.py` / `gtrs_aug_agent.py` 的 `compute_loss()` 直接消费。
- 训练时，loss 将轨迹重建/分类目标与 PDM 指标监督联合；推理时，仅取轨迹输出进入 `pdm_score.py` 仿真评分链路。

这使“模型结构设计”和“最终 PDM 指标”形成强耦合闭环，而不是与评测指标脱节的纯感知模型。

---

## 3. 数据与样本构建模块

### 3.1 场景筛选与加载（`navsim/common/dataloader.py`）

`SceneLoader` 是主入口，负责：
- 从原始 log 切分固定长度片段并过滤（路由、token、日志名、最大场景数等）。
- 可选加载 synthetic scenes，并按 stage one / stage two 组织 token。
- 基于 token 返回 `Scene` 或 `AgentInput`。

该设计直接服务于两阶段评测（原始场景 + 合成反应式场景）。

### 3.2 训练数据集（`navsim/planning/training/dataset.py`）

训练阶段将 `SceneLoader + feature/target builders` 组合为 `Dataset`：
- 支持在线构建样本。
- 支持 cache 模式复用预计算结果。

配合 `CacheOnlyDataset` 可在不重建 SceneLoader 的情况下训练。

---

## 4. 训练执行模块

### 4.1 训练主入口（`navsim/planning/script/run_training_dense.py`）

主流程：
1. Hydra 实例化 Agent。
2. 根据配置构建 train/val scene filter 与 SceneLoader。
3. 包装成 DataLoader。
4. 构建 `AgentLightningModule`。
5. 用 PyTorch Lightning Trainer（含 DDP）启动训练。

配置文件 `config/training/default_training.yaml` 定义了默认 dataloader、trainer、split 与 agent 选择机制。

### 4.2 Lightning 封装（`navsim/planning/training/agent_lightning_module.py`）

`AgentLightningModule` 将不同 Agent 的训练细节统一到：
- `_step()`：前向 + loss + log。
- `training_step()` / `validation_step()`：复用 `_step`。
- `predict_step()`：按 Agent 类型路由预测逻辑（如 GTRS、DP）。

它是“多模型统一训练栈”的关键胶水层。

---

## 5. 评测与仿真模块

### 5.1 PDM 评分入口（`navsim/planning/script/run_pdm_score.py`）

评测脚本的核心流程：
1. 实例化 `PDMSimulator`、`PDMScorer`、`Agent`。
2. 从 `MetricCacheLoader` 和 `SceneLoader` 获取样本。
3. 分 stage one/stage two 执行轨迹推理。
4. 调用 `pdm_score()` 计算单样本指标。
5. 聚合并计算最终分数（含加权指标与扩展 comfort 处理）。

### 5.2 单样本评分逻辑（`navsim/evaluate/pdm_score.py`）

`pdm_score()` 负责：
- 将模型输出轨迹从相对坐标转换到全局坐标。
- 用 `PDMSimulator` 执行 proposal 仿真。
- 调用 `PDMScorer` 得到各子指标和总分。
- 可结合 traffic policy 以及 human penalty filter 做修正。

这部分是“模型轨迹 → 仿真轨迹 → 指标分数”的核心闭环。

### 5.3 交通参与者策略（`navsim/traffic_agents_policies`）

通过 `AbstractTrafficAgentsPolicy` 抽象不同背景车行为（如 IDM、常速、日志回放），并在评分时与 ego 轨迹耦合仿真。

---

## 6. 缓存与加速模块（`navsim/planning/metric_caching`）

`caching.py` + `MetricCacheProcessor` 负责离线计算并保存评测缓存：
- 按日志并行分发任务。
- 构建 `NavSimScenario`。
- 计算并落盘 metric cache。
- 生成 metadata csv 供后续 `MetricCacheLoader` 快速索引。

这使评测不必重复构建重计算特征，显著降低整体耗时。

---

## 7. 配置与脚本组织方式

- **Hydra 配置分层**：`navsim/planning/script/config/*`。
  - `training/`：训练参数模板。
  - `pdm_scoring/`：评测参数模板。
  - `common/agent/*.yaml`：具体 agent 装配。
- **脚本入口**：`navsim/planning/script/run_*.py`。
- **一键运行 shell**：`scripts/training/*.sh`, `scripts/evaluation/*.sh`, `scripts/submission/*.sh`。

实现方式是“Python 入口 + Hydra 组合配置 + shell 封装批量参数”。

---

## 8. 端到端数据流（推荐理解路径）

1. `run_training_dense.py` 读取 Hydra 配置并实例化 Agent。  
2. `SceneLoader` 从日志切片成 scene/token。  
3. Feature/Target builders 产出训练张量。  
4. `AgentLightningModule` 驱动训练与日志。  
5. 推理时 Agent 输出轨迹。  
6. `run_pdm_score.py` + `pdm_score.py` 在仿真器中复现轨迹并评分。  
7. 缓存模块将中间结果持久化，支撑大规模重复评测。

---

## 9. 以 GTRS-Dense 为例：详细 inference 流程

下面按“**评测脚本调用路径**”拆解一次完整推理：

### 9.1 入口：`run_pdm_score.py` 实例化 Agent 并初始化

1. Hydra 根据配置实例化 `agent=gtrs_dense_*`（如 `gtrs_dense_vov`）。  
2. 调用 `agent.initialize()` 加载 checkpoint（`gtrs_agent.py` 中会移除部分词表相关 key 再 `load_state_dict`）。  
3. 同时构建 `SceneLoader`、`MetricCacheLoader`、`PDMSimulator`、`PDMScorer`，准备逐 token 推理与评分。

### 9.2 每个 token 的在线输入构建

1. `SceneLoader.get_agent_input_from_token(token)` 返回当前时刻的 `AgentInput`。  
2. `AbstractAgent.compute_trajectory()`（GTRS-Dense 未覆写，走基类流程）依次调用 `HydraFeatureBuilder`：
   - 从多相机帧拼接前视图/后视图并 resize，得到 `camera_feature`（及可选 back/左右视角）；
   - 组织 `status_feature`（驾驶指令、速度、加速度，按 `num_ego_status` 拼接）；
   - 额外保留 `ego_pose/ego_velocity/ego_acceleration` 供后续使用。
3. 特征字典自动加 batch 维（`unsqueeze(0)`），进入模型前向。

### 9.3 模型前向：`HydraModel.forward()`

1. **图像主干**：`HydraBackbone` 提取 BEV/网格特征。  
2. **维度对齐**：`downscale_layer(1x1 conv)` 将主干输出映射到 `tf_d_model`。  
3. **状态编码**：`_status_encoding` 将 ego status 映射为同维条件向量。  
4. **token + 位置嵌入**：图像 token 与 `_keyval_embedding` 相加形成 memory。  
5. **轨迹头解码**：`HydraTrajHead` 基于 memory + status 产生：
   - 轨迹输出 `trajectory`；
   - 候选/打分相关输出 `imi`；
   - 多项 PDM 相关指标 logits（碰撞、可行驶区域、TTC、progress、lane/traffic-light 等）。

> 说明：在纯 inference（提交/评测）阶段，核心必需输出是 `trajectory`；其余分支更多服务训练监督或分析。

### 9.4 轨迹后处理与返回

1. `compute_trajectory()` 从 `predictions["trajectory"]` 取出 batch 内第 1 个样本。  
2. 将 numpy poses 与 `trajectory_sampling` 封装成 `Trajectory` 对象返回。

这一步得到的是“ego 相对坐标系下”的未来轨迹（通常 4s horizon，具体由配置控制）。

### 9.5 与 PDM 评测链路衔接

`run_pdm_score.py` 拿到 `trajectory` 后会调用 `pdm_score()`：

1. `transform_trajectory()`：将相对轨迹变到全局坐标。  
2. `PDMSimulator.simulate_proposals()`：在动力学/约束下仿真。  
3. `traffic_agents_policy.simulate_environment()`：注入背景交通体交互。  
4. `PDMScorer.score_proposals()`：计算多子指标并聚合得分。  
5. 两阶段（stage one / stage two）结果再做最终汇总。

因此，GTRS-Dense inference 的工程闭环是：
**token → AgentInput → Hydra 特征构建 → HydraModel 前向出 trajectory → PDM 仿真评分**。

---

## 10. 总结

该代码库是一个“**多 Agent 统一接口 + Hydra 配置驱动 + PDM 仿真评分闭环**”的端到端自动驾驶规划框架：
- 训练、推理、评测接口一致，便于替换模型。
- 两阶段场景组织 + 交通策略仿真，强调评测真实性。
- 离线缓存与脚本化运行，强调工程可复现性与吞吐效率。
