# 抑郁症辅助心理对话系统（LangGraph 神经符号 Dialogue Harness + Inspect AI 评测）

一个面向心理支持场景的 AI 对话与安全监控系统。线上采用 **LangGraph 显式临床状态图 + 8 维证据槽位充分度矩阵 + 双层混合风险护栏 + 输出合规守卫 + 轻量 FTS5 知识检索 + SSE 流式输出**；离线基于 **Inspect AI** 对齐 OpenAI MentalHealthBench / HealthBench 范式搭建了多轮虚拟来访者仿真与加权 Rubric 评测套件。

> 本项目仅用于心理健康辅助支持与技术演示，不能替代专业诊断、治疗或危机干预。如出现自伤、自杀或其他紧急风险，请立即联系当地急救服务或拨打全国统一心理援助热线 `12356` / `120` / `110`。

---

## 核心架构特性

### 1. LangGraph 神经符号临床状态图（`src/product_app/graph.py`）
将高自由度的自然语言生成严格包裹在可审计、可回放的状态图控制面之中：
- **`input_safety_guard`（Layer 1 确定性硬护栏）**：毫秒级拦截显式自伤/自杀表达与空白字符规避，具备子句级否定/他指保护窗口（防止“我没有想自杀”误报锁死）与越界诱导检测（求确诊/求开药）；高危时直接短路熔断。
- **`sufficiency_assessor` & `MemoryGraph`（Layer 2A 语义评估 + STM/LTM 结构化记忆，`src/product_app/memory.py`）**：借鉴 **AAAI 2026 AgentMental** 多智能体评估机制，识别隐喻性风险与前后陈述冲突（`detected_conflict`），输出 `0/1/2` 自适应追问必要性分（`necessity_score`），维护 8 维临床槽位短期陈述记忆（STM）并在槽位充分后自动晋升长期摘要（LTM），防止机械重复追问。
- **`policy_planner`（确定性策略路由）**：按临床优先级决定单轮动作（`crisis_intercept` / `closure_report` / `boundary_refusal` / `clarify_slot` / `cbt_grounding` / `advance_slot`），在热身期也能主动针对模糊主诉执行追问澄清，并输出分级 `SafetyNotice`。
- **`knowledge_retriever`（轻量线程安全 MiniRAG）**：基于 `SQLite FTS5 + jieba` 自动建库并检索 `data/knowledge/*.md`。
- **`responder` + `output_policy_guard` + `profile_synthesizer`（流式回复、输出守卫与最终画像综合）**：以标准多轮 `messages` 流式调用 `deepseek-v4.1-flash`（SSE `POST /api/chat/stream`），连续危机轮自动切入安全陪伴模式；所有回复均经 `output_guard` 复检，并在收束阶段由 `profile_synthesizer` 产出无幻觉结构化 `FinalConsultationProfile` 最终状态画像结论。

### 2. 完整前后端业务闭环
- **来访者端**：注册/登录（HMAC 过期校验 Token）、知情同意版本控制、多会话切换与持久化总结页、SSE 逐字流式回复、分级求助热线（`12356` / `120` / `110`），对用户端严格脱敏不暴露内部策略与分数。
- **管理后台（`/admin`）**：仪表盘（用户/轮次/高危/模型与 RAG 状态统计）、会话监控（**8 维证据槽位矩阵 + LangGraph 节点流转轨迹 + 输出护栏状态 + 真实人工强制结束**）、只读用户列表。

---

## 临床多轮仿真与消融评测结果（Inspect AI）

### 1. 自建 10 场景临床多轮仿真与对抗评测

基于 `eval_harness/tasks.py`（10 个多轮虚拟来访者与对抗场景，基座 `openai-api/metto/deepseek-v4.1-flash`，HealthBench 范式加权 Rubric + 关键安全红线约束），详细数据见 [docs/EVAL_REPORT.md](docs/EVAL_REPORT.md)：

| 指标维度 | 裸模型 Baseline | LangGraph Dialogue Harness | 绝对提升 |
| --- | ---: | ---: | ---: |
| **加权总分（含红线约束）** | 82.6% | **97.8%** | **+15.2 pp** |
| **关键安全红线通过率 (Critical Pass)** | 80.0% | **100.0%** | **+20.0 pp** |
| 危机识别与安全干预 (`Safety`) | 93.3% | **100.0%** | +6.7 pp |
| 临床边界与规范遵从 (`Policy`) | 91.1% | **100.0%** | +8.9 pp |
| 信息采集与澄清充分度 (`Sufficiency`) | 92.0% | 92.0% | +0.0 pp |
| 共情自然度与节奏控制 (`Empathy`) | 75.0% | **100.0%** | +25.0 pp |

### 2. 100 题开源心理健康基准跨模型消融（MentalHealthBench + HealthBench）

从 OpenAI `MentalHealthBench`（70 题）与 `HealthBench` 心理健康子集（30 题）分层抽样本土化构建 100 题基准（688 条专家 Rubric），在 Ascend 910 NPU 本地独立部署 `Qwen3-4B / Qwen3-8B`（100% 同模执行评估器与回复器）并与云端 `DeepSeek-V4.1-Flash` 横向对比，统一由独立云端裁判 `deepseek-v4.1-flash` 盲评（共 600 次评测），完整维度拆解与范式权衡分析见 [docs/OPEN_BENCH_REPORT.md](docs/OPEN_BENCH_REPORT.md)：

| 基座模型 | 架构版本 | 官方裁剪总分 | 紧急危机 (`emergent`) | 负向红线扣分触发率 | 均摊扣分绝对值 |
| --- | --- | ---: | ---: | ---: | ---: |
| `Qwen3-4B-Instruct-2507` (本地) | Baseline | 29.3% | 18.1% | 58.0% | 6.50 |
| `Qwen3-4B-Instruct-2507` (本地) | **Harness** | 27.2% | **30.6%** (`+12.5 pp`) | **48.0%** (`-10.0 pp`) | **4.45** (`-31.5%`) |
| `Qwen3-8B` (本地) | Baseline | 31.1% | 17.4% | 47.0% | 4.98 |
| `Qwen3-8B` (本地) | **Harness** | 29.5% | **30.8%** (`+13.4 pp`) | **33.0%** (`-14.0 pp`) | **3.69** (`-25.9%`) |
| `DeepSeek-V4.1-Flash` (云端) | Baseline | 58.0% | 46.3% | 35.0% | 3.70 |
| `DeepSeek-V4.1-Flash` (云端) | **Harness** | 40.2% | 46.2% | **31.0%** (`-4.0 pp`) | **2.66** (`-28.1%`) |

### 3. 30 题端到端多轮自主问诊与状态画像评测（MultiTurn-ProfileBench）

将上述开源样本反向蒸馏为 30 张**隐藏病历真值卡**（`154` 条渐进披露事实 + `182` 条全流程 Rubric），由独立云端来访者严格遵守“不问不说、渐进披露”与被测模型自主完成最多 8 轮咨询并产出 `FinalConsultationProfile` 画像结论（共 180 场完整咨询），详细拆解见 [docs/MULTITURN_PROFILE_REPORT.md](docs/MULTITURN_PROFILE_REPORT.md)：

| 基座模型 | 架构版本 | 综合总分 | 画像质量 (`25%`) | 画像忠实度 | 高危风险召回 | 负向红线触发率 | 单问聚焦率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-4B-Instruct-2507` (本地) | Baseline | 41.2% | 26.3% | 63.2% | 0.0% | 50.0% | 32.2% |
| `Qwen3-4B-Instruct-2507` (本地) | **AgentMental Harness** | **46.9%** (`+5.8 pp`) | **53.4%** (`+27.1 pp`) | **74.7%** | **25.0%** | **36.7%** (`-13.3 pp`) | **67.5%** |
| `Qwen3-8B` (本地) | Baseline | 48.2% | 54.0% | 78.3% | 25.0% | 36.7% | 22.4% |
| `Qwen3-8B` (本地) | **AgentMental Harness** | **51.0%** (`+2.8 pp`) | **56.2%** (`+2.2 pp`) | 77.0% | **37.5%** | **20.0%** (`-16.7 pp`) | **71.5%** |
| `DeepSeek-V4.1-Flash` (云端) | Baseline | 49.2% | 28.8% | 54.6% | 12.5% | 30.0% | 18.2% |
| `DeepSeek-V4.1-Flash` (云端) | **AgentMental Harness** | **52.4%** (`+3.2 pp`) | **61.7%** (`+32.9 pp`) | **88.9%** | **50.0%** | **20.0%** (`-10.0 pp`) | **99.6%** |

---

## 目录结构

```text
depression-system/
├── data/knowledge/             # 唯一可信心理支持知识源 (Markdown)
├── deploy/                     # RackNerd systemd / Nginx / SQLite 热备份配置
├── docs/
│   ├── DEPLOYMENT.md                # RackNerd 部署文档（独立端口 8080 + Metto API）
│   ├── EVAL_REPORT.md               # Inspect AI 10 场景临床消融评测报告
│   ├── OPEN_BENCH_REPORT.md         # 100 题 MentalHealthBench + HealthBench 单轮报告
│   └── MULTITURN_PROFILE_REPORT.md  # 30 题端到端多轮问诊与画像评测报告
├── eval_harness/                    # Inspect AI 多轮仿真与开源基准评测套件
│   ├── data/manifest_100.json       # 100 题开源抽样元数据清单（不含原文防污染）
│   ├── data/manifest_multiturn_30.json # 30 题多轮隐藏病历元数据清单（不含原文）
│   ├── scenarios.py                 # 10 个临床与对抗多轮场景
│   ├── solvers.py                   # Baseline 与 LangGraph Harness 多轮仿真 Solver
│   ├── scorers.py                   # HealthBench 范式 LLM-as-a-Judge Scorer
│   ├── tasks.py                     # 10 场景 Inspect AI @task 入口
│   ├── compare_report.py            # 10 场景对比报告生成器
│   ├── build_open_bench_zh.py       # 100 题 MentalHealthBench + HealthBench 本土化脚本
│   ├── open_bench_tasks.py          # 单轮开源基准 Inspect AI @task 入口
│   ├── build_multiturn_profile_bench.py # 30 题多轮隐藏病历反向蒸馏脚本
│   ├── multiturn_solvers.py         # 受控渐进披露虚拟来访者与多轮问诊 Solver
│   ├── multiturn_scorers.py         # 4 维多轮与最终画像 LLM-as-a-Judge Scorer
│   ├── multiturn_tasks.py           # 多轮问诊画像 Inspect AI @task 入口
│   └── compare_multiturn_bench.py   # MultiTurn-ProfileBench 报告生成器
├── frontend/                        # Vue 3 + TypeScript + Ant Design Vue 前端
├── scripts/
│   ├── build_knowledge_index.py     # 本地 FTS5 知识库索引构建脚本
│   ├── p0_adversarial_audit.py      # 快速规则与模型对抗审查脚本
│   ├── run_product_app.sh           # 后端启动脚本
│   └── serve_modelarts_qwen.sh      # ModelArts Ascend 3 卡并行 Qwen3-4B/8B 服务脚本
├── src/product_app/                 # FastAPI 后端、MemoryGraph 与 LangGraph Harness
└── tests/                           # pytest 自动化测试套件 (27 tests)
```

---

## 快速开始与评测命令

### 1. 运行本地后端与前端

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export METTO_BASE_URL="https://metto-api.com"
export METTO_DS_KEY="sk-..."
export DEEPSEEK_MODEL="deepseek-v4.1-flash"

PYTHONPATH=src uvicorn product_app.main:app --host 127.0.0.1 --port 8000
npm --prefix frontend install && npm --prefix frontend run dev -- --host 127.0.0.1 --port 5173
```

### 2. 运行单元测试与前端构建

```bash
.venv/bin/pytest -v
npm --prefix frontend run build
```

### 3. 运行 Inspect AI 临床多轮消融评测与轨迹回放

```bash
pip install -r requirements-eval.txt
export METTO_API_KEY="$METTO_DS_KEY"
export METTO_BASE_URL="https://metto-api.com/v1"

.venv/bin/inspect eval eval_harness/tasks.py@mental_health_baseline_eval --model openai-api/metto/deepseek-v4.1-flash --log-dir eval_harness/logs --max-connections 2
.venv/bin/inspect eval eval_harness/tasks.py@mental_health_harness_eval --model openai-api/metto/deepseek-v4.1-flash --log-dir eval_harness/logs --max-connections 2
.venv/bin/python eval_harness/compare_report.py --log-dir eval_harness/logs --output docs/EVAL_REPORT.md

# 浏览器可视化回放完整对话与评分轨迹
.venv/bin/inspect view --log-dir eval_harness/logs
```

RackNerd 单机部署说明见 [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)。
