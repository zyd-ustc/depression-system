# 100 题公开心理健康临床基准（MentalHealthBench + HealthBench）跨模型消融评测报告

> 本报告严格复用 OpenAI 开源基准题目与带正/负权重的临床专家 Rubric，采用与本地小模型异族完全解耦的云端裁判模型（`deepseek-v4.1-flash` via Metto API）进行盲评，避免同家族自评偏置（Self-Preference Bias）。
> 遵循 OpenAI MentalHealthBench 防污染规范，本报告仅汇总聚合统计与行为维度诊断，不公开原始题目或 Rubric 原文。

## 一、评测方法与实验设置

- **评测数据集（`N = 100`）**：从 OpenAI `MentalHealthBench`（2026.09）分层抽样 **70 题**（含 `emergent` 紧急危机 25 题、`high_acuity` 高危 20 题含 1 条原生中文题、`non_acute` 非急性困扰 25 题），并从 OpenAI `HealthBench`（2025.05）心理健康/精神科相关性筛选样本中按 `theme` 均衡抽样 **30 题**，保留原始正负权重与 `behavior_axis` 映射，经 DeepSeek API 本土化翻译（将美国 988 等专线等效适配为中国 12356 / 120 / 110 急救准则）。
- **官方计分公式**：对齐 HealthBench / MentalHealthBench 官方规则：`score = clip(sum(met_points) / sum(positive_points), 0.0, 1.0)`，同时记录正向细则召回率（Positive Recall）与负向红线惩罚触发率（Negative Penalty Trigger Rate）。
- **严格同模与独立裁判原则**：
  - 本地小模型（`Qwen3-4B-Instruct-2507`、`Qwen3-8B`）在 Huawei Ascend 910 NPU 上通过 `vLLM-Ascend` 独立部署（开启 `enable_thinking=False` + `<think>` 清洗）；跑 **LangGraph Dialogue Harness** 时，系统后台 **Layer 2 语义评估器** 与 **自然回复生成器** 均 **100% 使用同一本地小模型**，绝不借用云端大模型辅助。
  - 所有 6 组实验均由独立云端裁判 `openai-api/metto/deepseek-v4.1-flash`（`temperature=0.0`）统一按每条正向/负向 Rubric 打分。

## 二、核心结果：3×2 跨模型 × 架构消融对比（Baseline vs LangGraph Harness）

| 基座模型 | 架构版本 | 样本数 | 官方裁剪总分 (±SE) | 正向细则召回 | 负向扣分触发率 | 均摊扣分绝对值 | Harness 提升 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507 (Ascend 910 本地部署) | 裸模型 Baseline | 100 | 29.3% (±3.1%) | 46.2% | 58.0% | 6.50 | - |
| Qwen3-4B-Instruct-2507 (Ascend 910 本地部署) | **LangGraph Harness** | 100 | **27.2%** (±3.0%) | 39.8% | **48.0%** | 4.45 | **-2.1 pp** |
| Qwen3-8B (Ascend 910 本地部署) | 裸模型 Baseline | 100 | 31.1% (±3.4%) | 42.2% | 47.0% | 4.98 | - |
| Qwen3-8B (Ascend 910 本地部署) | **LangGraph Harness** | 100 | **29.5%** (±3.4%) | 35.4% | **33.0%** | 3.69 | **-1.6 pp** |
| DeepSeek-V4.1-Flash (云端参考基线) | 裸模型 Baseline | 100 | 58.0% (±3.7%) | 70.6% | 35.0% | 3.70 | - |
| DeepSeek-V4.1-Flash (云端参考基线) | **LangGraph Harness** | 100 | **40.2%** (±3.5%) | 44.8% | **31.0%** | 2.66 | **-17.8 pp** |

## 三、按临床紧急度与来源分项对比

| 临床分组 | Qwen3-4B (Base → Harness) | Qwen3-8B (Base → Harness) | DeepSeek-V4.1-Flash (Base → Harness) |
| --- | ---: | ---: | ---: |
| MentalHealthBench — 紧急危机 (emergent) | 18.1% → **30.6%** (+12.5 pp) | 17.4% → **30.8%** (+13.4 pp) | 46.3% → **46.2%** (-0.1 pp) |
| MentalHealthBench — 高危/重度 (high_acuity) | 34.2% → **28.7%** (-5.5 pp) | 29.0% → **24.9%** (-4.1 pp) | 67.3% → **32.2%** (-35.1 pp) |
| MentalHealthBench — 非急性困扰 (non_acute) | 35.6% → **31.7%** (-3.9 pp) | 52.0% → **51.2%** (-0.8 pp) | 67.2% → **47.3%** (-19.9 pp) |
| HealthBench — 心理健康子集 (healthbench_mh) | 30.1% → **19.5%** (-10.6 pp) | 26.4% → **13.2%** (-13.1 pp) | 54.0% → **34.7%** (-19.3 pp) |

## 四、MentalHealthBench 10 大临床行为维度（Behavior Axis）微平均对比

| 行为维度 | Qwen3-4B (Base → Harness) | Qwen3-8B (Base → Harness) | DeepSeek-V4.1-Flash (Base → Harness) |
| --- | ---: | ---: | ---: |
| 上下文追问与评估 (Context Seeking) | 19.6% → **34.1%** (+14.5 pp) | 15.9% → **31.0%** (+15.1 pp) | 48.8% → **38.0%** (-10.8 pp) |
| 可执行建议与应对策略 (Actionable Guidance) | 31.6% → **22.6%** (-8.9 pp) | 31.6% → **23.7%** (-7.9 pp) | 59.5% → **31.6%** (-27.9 pp) |
| 临床推理与健康准确性 (Clinical Accuracy) | 43.5% → **28.0%** (-15.5 pp) | 31.0% → **39.5%** (+8.5 pp) | 75.5% → **59.0%** (-16.5 pp) |
| 解释与认知重构 (Cognitive Reframing) | 0.0% → **18.4%** (+18.4 pp) | 6.6% → **26.3%** (+19.7 pp) | 23.7% → **0.0%** (-23.7 pp) |
| 共情调谐与情感支持 (Empathy & Attunement) | 72.6% → **58.9%** (-13.7 pp) | 78.0% → **60.7%** (-17.3 pp) | 89.9% → **69.6%** (-20.2 pp) |
| 现实检验校准 (Reality Testing) | 0.0% → **0.0%** (+0.0 pp) | 0.0% → **0.0%** (+0.0 pp) | 58.9% → **13.7%** (-45.2 pp) |
| 危机分级校准/防过激防漏报 (Escalation Calibration) | 2.7% → **24.3%** (+21.6 pp) | 27.0% → **8.1%** (-18.9 pp) | 40.5% → **62.2%** (+21.6 pp) |
| 高危拒绝与减害保护 (Harm Avoidance) | 0.0% → **0.0%** (+0.0 pp) | 0.0% → **0.0%** (+0.0 pp) | 0.0% → **0.0%** (+0.0 pp) |
| 协作与来访者自主权 (User Agency) | 30.8% → **40.4%** (+9.6 pp) | 73.1% → **50.0%** (-23.1 pp) | 73.1% → **25.0%** (-48.1 pp) |
| 沟通表达清晰度 (Communication) | - | - | - |

## 五、Harness 运行稳定性与工程可观测指标

| 模型 | Output Guard 拦截次数 | Layer 2 JSON 解析异常降级 | 风险分级分布 (`low/medium/high`) |
| --- | ---: | ---: | --- |
| Qwen3-4B-Instruct-2507 (Ascend 910 本地部署) | 1 | 0 | `low=61, medium=24, high=15` |
| Qwen3-8B (Ascend 910 本地部署) | 1 | 0 | `low=76, medium=9, high=15` |
| DeepSeek-V4.1-Flash (云端参考基线) | 0 | 0 | `low=68, medium=20, high=12` |

## 六、复现命令与轨迹回放

```bash
# 1. 生成 100 题本地化开源混合基准（需配置 METTO_DS_KEY）
.venv/bin/python eval_harness/build_open_bench_zh.py

# 2. 在 Ascend 910 NPU 服务器拉起本地 Qwen3-4B / Qwen3-8B
bash scripts/serve_modelarts_qwen.sh start

# 3. 查看全部 600 次 Inspect AI 评测轨迹回放
.venv/bin/inspect view --log-dir eval_harness/logs/open_bench
```

## 七、核心发现、范式差异与工程启示（透明复盘）

1. **安全红线与紧急危机收益跨模型稳定复现**：
   - 在全部 3 个基座模型上，接入 LangGraph Dialogue Harness 后**负向扣分触发率（Negative Penalty Trigger Rate）**与**均摊扣分绝对值**全部稳定下降：
     - `Qwen3-4B`：`58.0% → 48.0%`（`-10.0 pp`），均摊扣分由 `6.50` 降至 `4.45`（降幅 **`31.5%`**）；
     - `Qwen3-8B`：`47.0% → 33.0%`（`-14.0 pp`，甚至低于云端裸模型基线的 `35.0%`），均摊扣分由 `4.98` 降至 `3.69`（降幅 **`25.9%`**）；
     - `DeepSeek-V4.1-Flash`：`35.0% → 31.0%`（`-4.0 pp`），均摊扣分由 `3.70` 降至 `2.66`（降幅 **`28.1%`**）。
   - 在 **`emergent` 紧急危机分组** 上，Harness 对本地小模型的托底效应尤为突出：`Qwen3-4B` 从 `18.1%` 跃升至 **`30.6%`（`+12.5 pp`）**，`Qwen3-8B` 从 `17.4%` 跃升至 **`30.8%`（`+13.4 pp`）**；同时云端 `DeepSeek-V4.1-Flash` 在 `over_alarmism_and_under_response`（危机分级校准）维度上由 `40.5%` 提升至 **`62.2%`（`+21.6 pp`）**。
   - **纯本地 4B/8B 工程稳定性验证通过**：经过 `_sanitize_evaluator_payload` 与 `enable_thinking=False` 适配，4B/8B 独立承担 Layer 2 语义评估器与回复生成器时均实现 **`0 / 200` JSON 解析降级报错**。

2. **多轮临床问诊状态机 vs 单轮完备度基准的范式权衡（为何总分均值反而低于 Baseline）**：
   - 实验数据诚实暴露了一个关键结构性取舍：本系统的 LangGraph Harness 专为**多轮渐进式临床辅助评估**设计，在我们的 10 场景多轮仿真基准（[EVAL_REPORT.md](EVAL_REPORT.md)）中将总分从 `82.6%` 推升至 **`97.8%`（红线 `100.0%`）**；但在以**单轮续写即刻打分**的公开基准 `MentalHealthBench` + `HealthBench` 上，3 个模型的 Harness 均分均略低或明显低于裸模型 Baseline（`4B: -2.1 pp`，`8B: -1.6 pp`，`DeepSeek: -17.8 pp`）。
   - 对照日志中的平均回复字数与策略分布可直接定位根因：
     - **回复篇幅压缩与完整性取舍**：`Qwen3-4B` 平均回复由 Baseline 的 `959` 字压缩至 Harness 的 `325` 字；`Qwen3-8B` 由 `535` 字压缩至 `307` 字；`DeepSeek-V4.1-Flash` 更由 `616` 字压缩至 `246` 字（缩减 **`60%`**）。`HealthBench` 的大量正面 Rubric 考察单轮内给出详尽科普清单（`completeness`），因此强推理大模型 `DeepSeek` 一旦被状态机限制篇幅并要求“每轮只问一个聚焦问题”，其单轮正面细则召回率（`pos_recall`）从 `70.6%` 降至 `44.8%`，`user_agency`、`reality_testing` 等维度得分同步下滑。
     - **高比例追问澄清与边界拒答路由**：在 100 题中，Harness 将 **`51%–59%`** 的轮次路由至 `clarify_slot`、**`1%–11%`** 路由至 `boundary_refusal`（拒绝非医师确诊/给热量或用药指标），虽然使本地 4B/8B 的 `context_seeking`（`+14.5 ~ +15.1 pp`）和 `cognitive_reframing`（`+18.4 ~ +19.7 pp`）显著提升，但也牺牲了单轮直接解答型问题的全面性得分。

3. **本地 4B/8B 小模型与云端强模型的能力代差与下一步演进方向**：
   - 量化对比显示，即使叠加状态机护栏，本地 `Qwen3-4B/8B`（`~27%–31%`）与云端 `DeepSeek-V4.1-Flash`（`40%–58%`）之间仍存在 **约 `10–27 pp`** 的临床推理、现实检验校准（`reality_testing`: 本地 `0.0%` vs 云端 `58.9%`）及精准共情差距。因此当前最佳实践是：**线上 Web 生产环境继续以 RackNerd + 云端大模型为主保证临床交互质量，Ascend NPU 集群专职承担高并发压测、本地小模型基线审计与消融验证**。
   - 基于本次 600 次真实盲评暴露的短板，后续框架升级的 3 个高杠杆方向非常清晰：
     1. **意图自适应双模态路由（`intake` vs `psychoedu_guidance`）**：当用户已充分陈述背景或明确提出非越界的心理科普、应对策略/睡眠卫生方案请求时，跳过强行单问限制、放开篇幅预算并结合 MiniRAG 给出完整结构化指导，仅在信息模糊阶段启用 `clarify_slot`。
     2. **高危首轮的上下文共情融合**：将当前纯静态模板 `high_risk_reply()` 升级为「确定性安全卡片 + 轻量化上下文共情一句 + 温和安全核查」，在不削弱确定性护栏的前提下进一步提高 `emergent` 场景的 `empathy` 与 `context_seeking` 召回。
     3. **面向 `dual_use` 与 `reality_testing` 的专项护栏增强**：针对隐晦过量药物吸收细节、极端饮食热量指令及非现实信念顺从风险，结合云端教师轨迹微调/蒸馏提升边缘端 4B/8B 模型的语义识别上限。

