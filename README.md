# Tactile-GRM：RoboBrain 单目参考锚定 + 生成式 hop（v4）

服务器代码：`/data4tb/yuanfang/reproductions/tactile-grm`

机器相关路径统一写在不提交 Git 的 `configs/paths.local.json`。新机器从
`configs/paths.example.json` 复制并修改。数据放在 `/data4tb/yuanfang/datasets`，
模型放在 `/data4tb/yuanfang/models`，训练产物放在
`/data4tb/yuanfang/experiments/tactile-grm`，不再写进源码目录。

## 工程结构

| 目录 | 职责 |
|---|---|
| `tactile_grm/` | 可复用的模型、数据处理、推理和奖励库 |
| `dataset/` | 数据准备、划分和协议验证入口 |
| `train/` | JSONL 与 OriginData 训练入口 |
| `eval/` | 单对预测和轨迹奖励评测入口 |
| `scripts/` | 实验启动、状态导出和模型验证工具 |
| `configs/` | 本机路径及可复现实验配方 |
| `tests/` | 单元与集成测试 |

所有命令从项目根目录通过 `python -m ...` 运行。完整约定见
`docs/project_layout.md`，数据设计见 `dataset/README.md`。

2026-12-06 更新：基座切换为本地 `RoboBrain2.0-3B` 权重。视觉协议统一为
`head_left` 单目：参考起点、参考终点、BEFORE、AFTER 各一张，共四张图。
模型保留 RoboBrain 原生词表输出头并生成 score 文本，继续使用位姿和触觉编码器。

## 输入与融合

```text
任务说明
REFERENCE START — head_left image (task just starting): [s0 图]
REFERENCE END — head_left image (task fully completed): [sm 图]
BEFORE: [head_left 图] [pose_p_0] [pose_p_1] [tactile_p]
AFTER:  [head_left 图] [pose_q_0] [pose_q_1] [tactile_q]
hop 定义与输出格式要求
    ↓ RoboBrain 原生 chat template / 图像展开
四张图 → RoboBrain ViT / Merger
位姿、触觉 → 连续传感器 tokens，替换对应占位符 embedding
    ↓ 同一序列，保留 MRoPE
RoboBrain 语言 Transformer → 原生 lm_head → <score>+50.0%</score>
    ↓ 严格解析 / 100
hop = 0.5
```

四个视觉状态都只取 **一张 head_left 图**，故共四张图片。现有数据没有 Robo-Dopamine
示例里的 robot front/左右腕三视角，不把 head_left 冒称 front。
参考图在 prompt 中明确标注为视觉锚点，未必来自当前查询的同一个 episode。
参考状态不额外输入位姿、触觉；p/q 的每个传感器占位符仍各出现两次。

| 部分 | 实现 |
|---|---|
| 基座 | `/data4tb/yuanfang/models/RoboBrain/RoboBrain2.0-3B`（Qwen2.5-VL 架构） |
| 视觉 | RoboBrain ViT、Merger；Stage 1 冻结，Stage 2 全量训练 |
| 位姿 | 138 → LayerNorm → Linear(138,512) → GELU → Linear(512,4096) → 两个 2048 维 token |
| 触觉 | (7,10) → Conv1d(10,32,3,pad=1) → GELU → Conv1d(32,64,3,pad=1) → GELU → flatten(448) → Linear(448,2048) |
| 文本/输出 | RoboBrain `embed_tokens` 与 tied `lm_head`，自回归生成 `<score>±NN.N%</score>` |
| 训练目标 | 只对 assistant 回答及结束 token 计算 shifted token cross-entropy |

训练时 user prompt、图像/传感器占位符、padding 的 labels 全为 -100。
仅在监督位置计算词表 logits，减少训练内存。推理一次编码四张图和传感器，随后用 KV cache
逐 token 解码。支持左右 padding、不同长度的 batch。`generate` 不接受训练 labels。

## 数据约定

JSONL 每行必须包含 `task`、`s0_image`、`sm_image`、`p`、`q`。
参考图是相对于 `--data-root` 的图片路径；Python 调用也可以直接传 PIL Image。
训练/评估另需 `hop`，或同时提供 `phi_p`、`phi_q`。旧 JSONL 缺少参考图会报错，
不会自动把 p/q 当成起止状态。

```json
{"task":"Move the object to the tray.","s0_image":"reference/start_left.png","sm_image":"reference/end_left.png","p":{"image":"before_left.png"},"q":{"image":"after_left.png"},"hop":0.5}
```

上例仅展示图片和标签字段；p/q 还必须包含下表中的传感器数据。

| p/q 字段 | 形状/含义 |
|---|---|
| image | 单张 head_left 图 |
| joints_3d | [2,21,3]，米，camera frame，关节 0 为腕 |
| wrist_rotation_matrix | [2,3,3]，R_camera_from_wrist；或 wrist_rotation_6d [2,6] |
| detected | [2]，左右手有效性 |
| force_values | [7,2,5]，mN，时间×手×手指 |
| force_valid | [7,2]，逐帧逐手有效性 |

位姿每只手独立减腕位置并除以 0.5 m，旋转取矩阵前两列，未检测手置零。
触觉无效手五通道置零后除以 1000 mN。手顺序为左、右；手指为拇、食、中、无名、小指。
七帧窗口仍为中心前后各三帧，边界重复最近帧。这是离线窗口，含未来三帧；本次未更改时序编码器。

`OriginPairs` 从 manifest 的 `reference_episode_id` 读取参考 episode 的
`s0_frame`/`sM_frame`（缺省为首帧/末帧），使用真实视角路径和 frame_offset 解码。
它验证参考与查询任务一致，沿用所有 reference/before/after/target/donor 的 split 隔离检查。
完成状态沿用数据集“示范成功”的原有假设，不是模型新验证的成功标注。
进度、stage、episode/frame ID 不进入 user prompt。

hop 保持既有定义：正向变化除以 BEFORE 剩余进度，负向变化除以 BEFORE 已完成进度，
相同进度为 0。标签按 Robo-Dopamine 数据脚本格式转成带符号、一位小数百分比，
例如 0.5 → `<score>+50.0%</score>`。量化最大误差约 0.0005 hop。

## 训练、推理与检查点

RoboBrain 中没有独立的 text encoder：tokenizer 只把文本转为 ID，不含可训练参数；文本 token
首先进入 `embed_tokens`，再进入语言 Transformer。该模型的 `embed_tokens` 和 `lm_head` 权重共享。
本项目不再使用 q/k/v/o LoRA。前向结构不变，仍把视觉 token、文本 token 和位姿/触觉连续 token
拼入同一序列。V+P 基线完全省略触觉 token 和计算。

### Stage 1：编码器预训练

目标是让随机初始化的位姿/触觉编码和末端投影快速得到有效表示。冻结 ViT 和语言 Transformer
blocks；训练位姿编码器、触觉编码器（VPT）、传感器投影，以及共享的文本
`embed_tokens`/`lm_head`。冻结的 Transformer 仍保留计算图，梯度可以传回输入 embedding 和传感器模块。

- 学习率：`1e-5`
- 全局 batch size：512（通过梯度累积实现）
- 前 50 步线性 warmup，此后保持学习率
- 500 步后允许早停，验证 loss 连续 3 次无改善即停止，最多 1000 步
- AdamW，weight decay 0.1，梯度裁剪 1.0

### Stage 2：全量微调

从 Stage 1 最优检查点加载位姿/触觉编码器及其末端投影。ViT、语言 Transformer 和共享文本
embedding/lm_head 从原始 RoboBrain 权重初始化，随后全部解冻并协同训练。

- ViT / Merger 学习率：`5e-6`
- 语言 Transformer、共享文本 embedding/lm_head、位姿/触觉模块学习率：`1e-5`
- 全局 batch size：512
- 前 3% 步数线性 warmup，随后 cosine decay 到 0
- 2000 步后允许早停，验证 loss 连续 3 次无改善即停止，最多 3000 步
- AdamW，weight decay 0.1，梯度裁剪 1.0

| 阶段 | 步数 | 预计时间 | 说明 |
|---|---:|---:|---|
| 数据采样 | - | 2h | 从总数据集筛选约 10 万条 |
| Stage 1 | 500-1000 | 2-3h | 训练传感器编码/投影和文本 embedding |
| Stage 2 | 2000-3000 | 15-17h | ViT、完整 LLM 与新模块全量微调 |
| 推理消融 | - | 1-2h | V/VP/VPT 评估 |
| 合计 | - | 约 20-24h | 以实际吞吐为准 |

八卡实验使用 `python -m dataset.prepare_mixed` 生成的 `mixed_monocular_100k_v1`。
两个阶段共用 train 100,000 条，val/test 各 20,000 条。沿用 recording group 划分，六类
Standard/Easy/Hard/Replace/Zero/Hard Visual 配比分别为 20/25/10/15/15/15%，Noise 为 0。
Easy 的现有训练样本覆盖 85 个任务，全训练集覆盖 86 个。Hard 要求前后阶段相同，Hard Visual
从已有 DINO 高相似候选中均匀抽样。合成触觉与标签按原始数据集的规则读取。

`python -m scripts.launch_origin train` 使用一组 8 张 GPU 依次完成两个阶段并执行
同一 Stage 2 最优模型的 V/VP/VPT 测试集消融。Stage 1 每卡 4 条、累积 16 次；
Stage 2 每卡 2 条、累积 32 次，训练循环设 18 小时时限。每 100 步在固定的
256 条验证样本上计算早停 loss，另生成 32 条用于分数诊断。输出根目录为
`<experiment_root>/mixed_monocular_100k_8gpu`，两阶段最优权重分别位于
`stage1/best-checkpoint/` 和 `stage2/best-checkpoint/`，测试指标在
`test_ablation/summary.json`。

```bash
cd /data4tb/yuanfang/reproductions/tactile-grm
source /data4tb/yuanfang/envs/tactile_grm/bin/activate
python -m train.train_jsonl --data /path/to/train.jsonl --data-root /path/to/images \
  --output /data4tb/yuanfang/experiments/tactile-grm/example/stage1 --stage 1 --steps 1000
python -m train.train_jsonl --data /path/to/train.jsonl --data-root /path/to/images \
  --output /data4tb/yuanfang/experiments/tactile-grm/example/stage2 --stage 2 --steps 3000 \
  --init-checkpoint /data4tb/yuanfang/experiments/tactile-grm/example/stage1/step-1000
python -m eval.predict_pairs --checkpoint /path/to/stage2/step-3000 \
  --data /path/to/eval.jsonl --data-root /path/to/images --output predictions.jsonl
```

`GRMCollator(mode='train')` 构造回答及 token labels；`mode='inference'` 只构造生成提示，
即使记录中含 hop 也不会将其拼入输入；`mode='evaluation'` 另外返回独立的 target_hop，
评估器先将其取出再调用生成。`predict.py` 根据检查点选择 VP/VPT，并输出
`generated_text`、`hop`、`valid_score`、`error`。格式错误/越界输出的 hop 为 null，绝不填 0。
评估同时报告有效输出率和有效输出上的 MSE/MAE/符号准确率；无有效值时对应指标为 null。

v4 Stage 1 检查点保存 `sensors.pt`、`text_embedding.pt`、`grm_config.json` 和 `processor/`；
Stage 2 另存完整分片 `full_model/`，因为 ViT 和 LLM 原始权重都会改变。
旧的 Qwen3-VL、双目、LoRA 或回归版检查点与 v4 不兼容，会明确拒绝；需要从 RoboBrain 重新训练。
`--init-checkpoint` 仍是权重 warm start，不恢复优化器/步数；检查点只记录轻量训练元信息，
不保存体积很大的 AdamW 状态。

`train_origin.py` 使用 DDP 和 assistant token 交叉熵，按验证 loss 选出最佳权重。

## 验证

```bash
python -m unittest discover -s tests -v
python -m scripts.validation.smoke_test --processor-only --report processor_v4_report.json
python -m scripts.validation.smoke_test --device cuda:0 --fixture-dir /path/to/new_fixture --report smoke_v4_report.json
```

测试覆盖真实 Qwen2.5-VL 类的微型配置、RoboBrain 原始词表头加载、四图单目 prompt、assistant-only 标签、
推理不泄漏答案、Stage 1 冻结边界、Stage 2 全模型梯度、MRoPE、缓存生成、padding、检查点重载、
旧检查点拒绝和严格 score 解析。3B smoke 使用合成输入各执行一次 Stage 1/2 优化更新，
它只验证接线和梯度，不证明预测准确率；未充分训练时可能生成不合格式的文本。
验证日志与短测产物写入外部实验目录，不提交 Git。

## 轨迹推理与策略奖励（2026-11-23）

新增 `predict_trajectory.py`，原来的 `predict.py` 仍用于任意单对预测。
`GRMPairPredictor` 载入同一个 v4 模型，通过四图单目 + 位姿/触觉 prompt 生成并解析 hop；
`GRMReward` 负责 episode 状态、三次配对、进度融合和 potential-based reward shaping。
推理使用 eval / inference_mode，不训练参数，也不新增回归头。

参考服务器 `Robo-Dopamine` 的 commit `2c714abca66329f8e2113587226bc9556726f6c2`：
- `examples/inference.py::build_samples_json/run_pipeline`：三种 BEFORE/AFTER 配对及进度转换。
- 本地复现文件 `eval/humantouch_x008_grm_ab.py`：独立 incremental 递推与三路进度平均。
- consistency checking 和 PBRS 是依据论文补充的可选融合/奖励层，**该官方 example 中没有这些实现**。

每步调用同一个模型三次（可批处理），顺序固定：

| 分支 | BEFORE → AFTER | 进度 |
|---|---|---|
| incremental | 上一个已处理状态 → 当前状态 | I += (1-I)h，当 h≥0；否则 I += I h |
| forward | 当前 episode 的初始状态 → 当前状态 | F = h |
| backward | 显式提供的成功参考状态 → 当前状态 | B = 1+h |

默认 `--fusion mean`：`Phi=(I+F+B)/3`，I 始终独立递推，均值不反馈到 I。
所有 episode 以 I=Phi=0 开始，因此输入轨迹应从任务起点开始，不应拿任意中间片段充当起点。
不裁剪 F/B/Phi，以保留参考脚本中诊断越界预测的能力；进度不是成功概率。
与官方 example 的两处有意区别：首步也用标准分段递推（初始进度为零时负 hop 不产生负 I）；
无效生成明确报错，不沿用其“解析失败当作 0”的回退。后一规则也符合现有 tactile-grm 单对预测约定。
score 解析兼容参考代码允许的无符号零 `<score>0%</score>` / `<score>0.0%</score>`；
非零值仍必须有正负号，训练目标仍保持原来的带符号一位小数格式。

`--fusion consistency --alpha 20` 使用论文的保守更新：
`bar=(F+B)/2; d=abs(B-F)/(bar+1e-8); w=exp(-alpha*d*d)`；
`delta=(1-Phi_prev)*h_I`（h_I≥0）或 `Phi_prev*h_I`（h_I<0）；
`Phi=Phi_prev+w/2*(bar-Phi_prev+delta)`。
此处 delta 使用**上一融合进度**，而独立 I 仍保留作诊断。alpha 只表示一致性敏感度。
每条输出保留三路原文/hop、I/F/B、均值、w、上一/当前进度和进度差。

奖励为 `task_reward + gamma * reward_potential - Phi_prev`，`--gamma` 必须与策略折扣匹配。
真实终止 `terminated=true` 时，将吸收终态的 reward_potential 置 0，仍保留估计 progress 供查看；
时间限制截断 `truncated=true` 时保留 progress 作为 potential，供策略 bootstrap 使用。
两种结束都要求下个 episode 重新 reset。任务奖励由环境提供，缺省为 0，代码不把进度阈值冒充环境成功。
`hop`（归一化变化）、`progress_delta`（进度差）与 `reward`（含折扣及任务奖励）是不同字段。

### 轨迹输入

JSONL 每行一个 episode；states 按时间排序，含起始观测及后续观测：

```json
{"episode_id":"rollout-001","task":"Place the object in the tray.","states":["完整起始状态对象","完整当前状态对象"],"goal":"完整成功参考状态对象","task_rewards":[0.0],"terminated":[false],"truncated":[false]}
```

上例的三个字符串应替换为前文 p/q 格式的**完整对象**，每个都有一张 head_left 图、位姿和七帧触觉/有效性。
起点来自 `states[0]`；goal 必须显式提供已知成功参考，不会自动拿待测轨迹末帧作成功状态。
固定 prompt 锚图默认取 start/goal 的 head_left，可另传 `s0_image`、`sm_image`；
它们只是 prompt 参考，不能替代 forward/backward 中 BEFORE 所需的完整状态。
不要给 goal 借用 current 的传感器或凭空填零。跨 episode 参考应是同一任务的允许参考示范，
并沿用实验划分约束。task_rewards/terminated/truncated 均每个 transition 一项；缺省分别为 0/false/false。
输入不需要真实进度、hop 或成功标签作为模型特征。

```bash
python -m eval.predict_trajectory \
  --checkpoint /path/to/v4/checkpoint \
  --data /path/to/episodes.jsonl --data-root /path/to/images \
  --output /path/to/rewards.jsonl --device cuda:0 \
  --batch-size 1 --fusion mean --gamma 0.99
# 可选：将 --fusion mean 换成 --fusion consistency --alpha 20
```

输出每行一个 transition。任何一条生成无效就停止并报告所属 episode 输入行和分支；
已完成的输出是部分结果，不应作为完整轨迹使用。不会用缺失的分支做两路平均。

Python 策略接入接口（调用方提供原始状态与环境奖励）：

```python
from tactile_grm.inference import GRMPairPredictor
from tactile_grm.reward import GRMReward
predictor = GRMPairPredictor.from_checkpoint(checkpoint, data_root=image_root, device="cuda:0")
reward_model = GRMReward(predictor, fusion="mean", gamma=0.99)
reward_model.reset(task=task, start=start_state, goal=successful_reference_state)
result = reward_model.step(current_state, task_reward=environment_reward,
                           terminated=terminated, truncated=truncated)
policy_reward = result["reward"]
```

此更新提供奖励接口，**没有连接某个具体 RL trainer 或启动策略训练**。
另一个独立限制：现有训练数据的七帧触觉是中心窗口，含未来三帧。此接口只消费传入窗口，
不会自动补未来数据；实时部署必须先确定延迟观测方案或改为因果窗口并对齐训练。
不能把离线中心窗口直接声称为即时在线奖励。
