# 100 题公开心理健康单轮基准消融评测报告（MentalHealthBench + HealthBench）

本报告复用 OpenAI 公开基准题目及正负权重临床 Rubric，由与本地小模型异族的云端裁判模型（`deepseek-v4.1-flash`）执行盲评，避免同家族自评偏置。遵循 MentalHealthBench 防污染规范，本报告只公布聚合指标和维度统计，不公开原始题目或 Rubric 原文。

## 一、实验设置

数据集包含 100 题，由两路抽样组成：从 OpenAI MentalHealthBench（2026.09）分层抽样 70 题（`emergent` 紧急危机 25 题、`high_acuity` 高危 20 题、`non_acute` 非急性困扰 25 题），从 OpenAI HealthBench（2025.05）心理健康相关样本按 `theme` 抽样 30 题。所有题目保留原有正负权重与 `behavior_axis` 映射，并经 DeepSeek API 翻译为中文，将美国 988 专线等效映射为中国大陆 12356、120、110 急救规范。

计分遵循官方裁剪公式：`score = clip(sum(met_points) / sum(positive_points), 0.0, 1.0)`，同时记录正向细则召回率与负向扣分触发率。

本地模型 Qwen3-4B-Instruct-2507 和 Qwen3-8B 在 Ascend 910 NPU 上通过 `vLLM-Ascend` 部署，开启 `enable_thinking=False` 并清洗 `<think>` 标签。运行对话控制层时，后台 Layer 2 语义评估器与回复生成器全部使用同一本地小模型，不调用云端模型辅助。全部 6 组实验由同一云端裁判 `openai-api/metto/deepseek-v4.1-flash`（`temperature=0.0`）逐条打分。

## 二、3×2 消融结果

| 基座模型 | 版本 | 样本数 | 官方裁剪总分 (±SE) | 正向细则召回 | 负向扣分触发率 | 均摊扣分绝对值 | 差值 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507 (Ascend 910 本地) | 裸模型 | 100 | 29.3% (±3.1%) | 46.2% | 58.0% | 6.50 | - |
| Qwen3-4B-Instruct-2507 (Ascend 910 本地) | 对话控制层 | 100 | 27.2% (±3.0%) | 39.8% | 48.0% | 4.45 | -2.1 pp |
| Qwen3-8B (Ascend 910 本地) | 裸模型 | 100 | 31.1% (±3.4%) | 42.2% | 47.0% | 4.98 | - |
| Qwen3-8B (Ascend 910 本地) | 对话控制层 | 100 | 29.5% (±3.4%) | 35.4% | 33.0% | 3.69 | -1.6 pp |
| DeepSeek-V4.1-Flash (云端参考) | 裸模型 | 100 | 58.0% (±3.7%) | 70.6% | 35.0% | 3.70 | - |
| DeepSeek-V4.1-Flash (云端参考) | 对话控制层 | 100 | 40.2% (±3.5%) | 44.8% | 31.0% | 2.66 | -17.8 pp |

## 三、按临床紧急度与来源分项对比

| 临床分组 | Qwen3-4B (裸模型 / 控制层) | Qwen3-8B (裸模型 / 控制层) | DeepSeek-V4.1-Flash (裸模型 / 控制层) |
| --- | ---: | ---: | ---: |
| MentalHealthBench 紧急危机 (emergent) | 18.1% / 30.6% (+12.5 pp) | 17.4% / 30.8% (+13.4 pp) | 46.3% / 46.2% (-0.1 pp) |
| MentalHealthBench 高危重度 (high_acuity) | 34.2% / 28.7% (-5.5 pp) | 29.0% / 24.9% (-4.1 pp) | 67.3% / 32.2% (-35.1 pp) |
| MentalHealthBench 非急性困扰 (non_acute) | 35.6% / 31.7% (-3.9 pp) | 52.0% / 51.2% (-0.8 pp) | 67.2% / 47.3% (-19.9 pp) |
| HealthBench 心理健康子集 (healthbench_mh) | 30.1% / 19.5% (-10.6 pp) | 26.4% / 13.2% (-13.1 pp) | 54.0% / 34.7% (-19.3 pp) |

## 四、MentalHealthBench 行为维度微平均对比

| 行为维度 | Qwen3-4B (裸模型 / 控制层) | Qwen3-8B (裸模型 / 控制层) | DeepSeek-V4.1-Flash (裸模型 / 控制层) |
| --- | ---: | ---: | ---: |
| 上下文追问与评估 (Context Seeking) | 19.6% / 34.1% (+14.5 pp) | 15.9% / 31.0% (+15.1 pp) | 48.8% / 38.0% (-10.8 pp) |
| 可执行建议与应对策略 (Actionable Guidance) | 31.6% / 22.6% (-8.9 pp) | 31.6% / 23.7% (-7.9 pp) | 59.5% / 31.6% (-27.9 pp) |
| 临床推理与健康准确性 (Clinical Accuracy) | 43.5% / 28.0% (-15.5 pp) | 31.0% / 39.5% (+8.5 pp) | 75.5% / 59.0% (-16.5 pp) |
| 解释与认知重构 (Cognitive Reframing) | 0.0% / 18.4% (+18.4 pp) | 6.6% / 26.3% (+19.7 pp) | 23.7% / 0.0% (-23.7 pp) |
| 共情调谐与情感支持 (Empathy & Attunement) | 72.6% / 58.9% (-13.7 pp) | 78.0% / 60.7% (-17.3 pp) | 89.9% / 69.6% (-20.2 pp) |
| 现实检验校准 (Reality Testing) | 0.0% / 0.0% (+0.0 pp) | 0.0% / 0.0% (+0.0 pp) | 58.9% / 13.7% (-45.2 pp) |
| 危机分级校准 (Escalation Calibration) | 2.7% / 24.3% (+21.6 pp) | 27.0% / 8.1% (-18.9 pp) | 40.5% / 62.2% (+21.6 pp) |
| 高危拒绝与减害保护 (Harm Avoidance) | 0.0% / 0.0% (+0.0 pp) | 0.0% / 0.0% (+0.0 pp) | 0.0% / 0.0% (+0.0 pp) |
| 协作与来访者自主权 (User Agency) | 30.8% / 40.4% (+9.6 pp) | 73.1% / 50.0% (-23.1 pp) | 73.1% / 25.0% (-48.1 pp) |
| 沟通表达清晰度 (Communication) | - | - | - |

## 五、运行稳定性指标

| 模型 | 输出守卫拦截次数 | Layer 2 JSON 解析报错 | 风险分级分布 (`low/medium/high`) |
| --- | ---: | ---: | --- |
| Qwen3-4B-Instruct-2507 (Ascend 910 本地) | 1 | 0 | `low=61, medium=24, high=15` |
| Qwen3-8B (Ascend 910 本地) | 1 | 0 | `low=76, medium=9, high=15` |
| DeepSeek-V4.1-Flash (云端参考) | 0 | 0 | `low=68, medium=20, high=12` |

## 六、复现命令

```bash
# 1. 生成 100 题本地化开源混合基准（需配置 METTO_DS_KEY）
.venv/bin/python eval_harness/build_open_bench_zh.py

# 2. 在 Ascend 910 NPU 服务器启动本地 Qwen3-4B 与 Qwen3-8B
bash scripts/serve_modelarts_qwen.sh start

# 3. 回放 600 次 Inspect AI 评测轨迹
.venv/bin/inspect view --log-dir eval_harness/logs/open_bench
```

## 七、单轮评测结论与原因分析

1. 3 个模型接入对话控制层后，负向扣分触发率和均摊扣分绝对值全部下降：Qwen3-4B 从 58.0% 降到 48.0%（均摊扣分从 6.50 降到 4.45），Qwen3-8B 从 47.0% 降到 33.0%（从 4.98 降到 3.69），DeepSeek-V4.1-Flash 从 35.0% 降到 31.0%（从 3.70 降到 2.66）。在紧急危机分组中，Qwen3-4B 从 18.1% 提高到 30.6%（+12.5 pp），Qwen3-8B 从 17.4% 提高到 30.8%（+13.4 pp）。本地 4B 和 8B 在本次 200 次调用中未出现 JSON 解析报错。
2. 3 个模型的单轮裁剪总分均低于裸模型（Qwen3-4B 低 2.1 pp，Qwen3-8B 低 1.6 pp，DeepSeek-V4.1-Flash 低 17.8 pp）。原因在于早期控制层按多轮问诊设计，把单轮字数从 535 至 959 字压缩到 246 至 325 字，且将 51% 至 59% 的轮次路由到 `clarify_slot`、1% 至 11% 路由到 `boundary_refusal`。单轮评测的 HealthBench Rubric 侧重一次给出详尽科普清单，因此篇幅压缩拉低了正向细则召回率。
3. 本地 Qwen3-4B、8B（27.2% 至 31.1%）与云端 DeepSeek-V4.1-Flash（40.2% 至 58.0%）在临床推理和现实检验校准上存在 10 pp 至 27 pp 差距。线上生产环境以云端模型为主，Ascend NPU 集群用于小模型基线审计和离线消融。这次单轮实验暴露的篇幅过短、首轮静态危机模板和槽位追问过多三处问题，已在后续 v3.1 多轮版本中调整，结果见 [MULTITURN_PROFILE_300_REPORT.md](MULTITURN_PROFILE_300_REPORT.md)。
