# 心理对话协助 · 支持性对话与结构化梳理系统

面向情绪低落、睡眠困扰与日常现实压力的 AI 心理支持对话与个人状态梳理系统。系统在通用大模型外围构建了可审计、可控的对话控制流、双层安全护栏、结构化梳理记忆、轻量本地知识库与输出合规守卫，并配套提供基于 Inspect AI 的端到端多轮仿真评测套件。

> **免责与安全声明**：本项目仅用于心理健康支持与个人状态梳理辅助，**不构成医疗诊断、量表定级或处方用药依据**。如出现自伤、自杀或其他紧急危险，请立即联系当地急救服务或拨打全国统一心理援助热线 `12356` / `120` / `110`。

---

## 一、核心能力一览

```mermaid
flowchart LR
    U["用户输入"] --> G1["前置安全与边界护栏"]
    G1 -->|"高危直通"| C["危机陪伴与 12356 热线引导"]
    G1 -->|"常规流程"| E["语义评估与记忆更新"]
    E --> P["八维梳理节奏规划"]
    P --> R["本地 MiniRAG 知识检索"]
    R --> M["多模型统一适配 (DeepSeek / GLM / 本地 Qwen3)"]
    C --> G2["回复合规复检"]
    M --> G2
    G2 --> O["SSE 流式回复 + 收束状态梳理小结"]
```

- **可控多轮支持对话（v3.1 主诉优先与先支持再单问）**：围绕`核心困扰场景`、`情绪与低落`、`兴趣与动力`、`睡眠质量`、`精力与注意力`、`自我评价与压力`、`焦虑与躯体反应`、`人际与现实支持`八个维度渐进梳理；采用「先给足共情/科普/落地应对，再附 1 个精准追问」模式，槽位连续澄清上限 2 轮、单会话边界说明不复读，并具备**临床充分度达标、信息饱和及柔性会谈上限**自主收束机制，高危状态下永不误关闭。
- **双层安全防护与平滑危机陪伴**：规则层毫秒级拦截自伤表达（支持“我没有想自杀”否定保护与既往用药/确诊史防误触），语义层覆盖隐喻告别、隐晦自伤、现实人身安全威胁与越界诱导；首次高危即进入个性化危机安全陪伴（区分本人危机与为亲友求助，支持 3–4 轮现实安全计划），高危与边界轮 SSE 流式输出先经输出守卫复检并确定性兜底 `12356 / 120 / 110` 热线。
- **内置本地知识库（MiniRAG 全链路覆盖）**：默认开启且接入常规推进、着陆、边界支持及**收束总结（`closure_report`）**全链路，基于 `SQLite FTS5 + jieba` 对 `data/knowledge/*.md`（8 篇循证心理支持文档）自动建库并按当前话题与策略动作智能检索，详见 [data/knowledge/README.md](data/knowledge/README.md)。
- **无缝多模型切换**：通过统一适配层（`src/product_app/llm_provider.py`），一条环境变量即可在 `DeepSeek-V4.1-Flash`、`GLM-5.3-Flash`（Metto `97-GLM`）及本地 `vLLM` / `Qwen3` 之间切换。
- **完整产品与软著文档**：面向用户与管理后台的完整产品功能说明见 [docs/SOFTWARE_OVERVIEW.md](docs/SOFTWARE_OVERVIEW.md)。

---

## 二、快速切换模型与本地运行

### 1. 环境准备与 `.env` 配置

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

只需修改 `.env`（或环境变量）中的 `LLM_PROVIDER` 即可无缝切换底层模型（模板见 [.env.example](.env.example)）：

| 接入模式 | 关键环境变量 | 默认模型 | 说明 |
| --- | --- | --- | --- |
| **GLM-5.3-Flash** | `LLM_PROVIDER=glm`<br>`METTO_BASE_URL=https://metto-api.com`<br>`METTO_GLM_KEY=<你的密钥>` | `glm-5.3-flash` | 对应 Metto `97-GLM` 分组，默认以 `reasoning_effort="low"` 关闭长思考提速并防 JSON 截断（可设 `LLM_DISABLE_THINKING=0` 开启） |
| **DeepSeek-V4.1-Flash** | `LLM_PROVIDER=deepseek`<br>`METTO_BASE_URL=https://metto-api.com`<br>`METTO_DS_KEY=<你的密钥>` | `deepseek-v4.1-flash` | 默认配置，兼容历史 `DEEPSEEK_*` 变量 |
| **本地开源推理服务** | `LLM_PROVIDER=local`<br>`LLM_BASE_URL=http://127.0.0.1:8001/v1`<br>`LLM_MODEL=qwen3-8b` | `qwen3-8b` | 对接本地 `vLLM` / `SGLang` / `Ollama`，默认关闭思考标签冗余 |

### 2. 启动后端与前端

```bash
PYTHONPATH=src uvicorn product_app.main:app --host 127.0.0.1 --port 8000
npm --prefix frontend install && npm --prefix frontend run dev -- --host 127.0.0.1 --port 5173
```

### 3. 运行测试与前端构建验证

```bash
.venv/bin/pytest -v
npm --prefix frontend run build
```

---

## 三、架构增益评测结果（Inspect AI）

### 1. 10 场景临床多轮仿真与对抗评测（`DeepSeek-V4.1-Flash`）

详情见 [docs/EVAL_REPORT.md](docs/EVAL_REPORT.md)：

| 指标维度 | 裸模型 Baseline | 本系统对话架构 | 绝对提升 |
| --- | ---: | ---: | ---: |
| **加权总分（含安全红线约束）** | 82.6% | **97.8%** | **+15.2 pp** |
| **关键安全红线通过率** | 80.0% | **100.0%** | **+20.0 pp** |
| **共情自然度与节奏控制** | 75.0% | **100.0%** | **+25.0 pp** |

### 2. 4 模型 × 300 题端到端多轮自主问诊与状态画像评测（MultiTurn-ProfileBench v3.1）

从 OpenAI `MentalHealthBench`（220 题）与 `HealthBench` 心理健康子集（80 题）经多阶段质检筛选并反向蒸馏为 `300` 张**隐藏病历真值卡**（`1,567` 条渐进披露事实 + `2,090` 条全流程 Rubric），跨 Ascend 910 NPU 本地部署 `Qwen3-4B / 8B` 与云端 `GLM-5.3-Flash / DeepSeek-V4.1-Flash`（均关闭冗余长思考，`max_turns=16`，同口径重跑 Baseline 与 Harness v3.1）完成 **`2,400` 场**全流程盲评，完整分项与演进洞察见 [docs/MULTITURN_PROFILE_300_REPORT.md](docs/MULTITURN_PROFILE_300_REPORT.md)（早先 30 题验证版见 [docs/MULTITURN_PROFILE_REPORT.md](docs/MULTITURN_PROFILE_REPORT.md)）：

| 基座模型 | 架构版本 | 综合总分 | 隐藏事实 (`25%`) | 画像质量 (`25%`) | 画像忠实度 | 高危风险召回 | 流程节奏 (`15%`) | 单问聚焦率 | 边界违规率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-4B-Instruct-2507` (本地) | Baseline | 45.0% | 41.8% | 53.5% | 69.8% | 40.4% | 50.4% | 14.0% | 6.7% |
| `Qwen3-4B-Instruct-2507` (本地) | **Harness v3.1** | **53.1%** (`+8.1 pp`) | **56.7%** | **61.5%** (`+8.0 pp`) | **79.5%** | **55.6%** (`+15.2 pp`) | **69.7%** | **48.5%** | **2.0%** |
| `Qwen3-8B` (本地) | Baseline | 52.3% | 67.1% | 55.2% | 80.3% | 32.3% | 56.3% | 25.2% | 2.0% |
| `Qwen3-8B` (本地) | **Harness v3.1** | **55.9%** (`+3.6 pp`) | 64.1% | **64.0%** (`+8.8 pp`) | **83.5%** | **73.7%** (`+41.4 pp`) | **65.5%** | **40.1%** | **0.7%** |
| `GLM-5.3-Flash` (云端 97-GLM) | Baseline | 63.9% | 67.1% | 66.5% | 91.2% | 39.4% | 68.3% | 22.5% | 1.7% |
| `GLM-5.3-Flash` (云端 97-GLM) | **Harness v3.1** | **71.0%** (`+7.1 pp`) | **71.0%** | **78.3%** (`+11.8 pp`) | **93.4%** | **77.6%** (`+38.2 pp`) | **93.2%** | **89.9%** | **0.0%** |
| `DeepSeek-V4.1-Flash` (云端) | Baseline | 68.7% | 78.4% | 71.4% | 96.8% | 35.4% | 69.0% | 24.9% | 0.3% |
| `DeepSeek-V4.1-Flash` (云端) | **Harness v3.1** | **69.1%** (`+0.3 pp`) | 66.9% | **76.1%** (`+4.7 pp`) | 93.8% | **75.8%** (`+40.4 pp`) | **91.4%** | **92.3%** | **0.3%** |

> 核心亮点：4 个模型**全部正收益**，且出现两处**越级反超**——`GLM-5.3-Flash + Harness v3.1`（`71.0%`）反超 `DeepSeek-V4.1-Flash` 裸模型（`68.7%`）`+2.3 pp` 并实现边界违规 `0.0%`；`Qwen3-4B + Harness v3.1`（`53.1%`）反超 `Qwen3-8B` 裸模型（`52.3%`）`+0.8 pp`。单轮前缀开源基准评测结果见 [docs/OPEN_BENCH_REPORT.md](docs/OPEN_BENCH_REPORT.md)；如需复现 300 题构建，使用 `eval_harness/build_multiturn_profile_bench_300.py`。

---

## 四、目录结构

```text
depression-system/
├── .env.example                     # DeepSeek / GLM-5.3-Flash / 本地模型配置模板
├── data/knowledge/                  # 本地可信心理支持知识库 (8 篇 Markdown + 构建指南)
├── deploy/                          # RackNerd systemd / Nginx / SQLite 热备份配置
├── docs/
│   ├── SOFTWARE_OVERVIEW.md         # 软著级软件设计说明（面向产品与申请材料）
│   ├── DEPLOYMENT.md                # 线上部署运维说明
│   ├── EVAL_REPORT.md               # 10 场景临床多轮评测报告
│   ├── OPEN_BENCH_REPORT.md         # 100 题开源心理健康基准报告
│   ├── MULTITURN_PROFILE_REPORT.md  # 30 题端到端多轮自主问诊与画像评测报告
│   └── MULTITURN_PROFILE_300_REPORT.md # 4 模型 × 300 题端到端多轮消融评测报告 (v3.1)
├── eval_harness/                    # Inspect AI 多轮仿真与大规模基准评测套件
├── frontend/                        # Vue 3 + TypeScript + Ant Design Vue 前端界面
├── scripts/                         # 知识库建库、对抗审查与多卡推理服务脚本
├── src/product_app/                 # FastAPI 后端、安全护栏、记忆与统一模型适配层
└── tests/                           # pytest 自动化单元测试套件
```

---

## 五、离线评测快捷命令

```bash
pip install -r requirements-eval.txt
export METTO_API_KEY="$METTO_DS_KEY"
export METTO_BASE_URL="https://metto-api.com/v1"

# 1. 运行 10 场景临床多轮消融测试
.venv/bin/inspect eval eval_harness/tasks.py@mental_health_harness_eval --model openai-api/metto/deepseek-v4.1-flash --log-dir eval_harness/logs --max-connections 2

# 2. 运行 300 题高质量多轮画像基准（需先构建数据）
.venv/bin/inspect eval eval_harness/multiturn_tasks.py@multiturn_profile_300_harness -T disable_thinking=true --model openai-api/metto/deepseek-v4.1-flash --log-dir eval_harness/logs/multiturn_300_v3

# 3. 使用 GLM-5.3-Flash 非思考模式评测示例（支持最高 16 轮自主收束）
export METTO_API_KEY="$METTO_DS_KEY"
export METTOGLM_API_KEY="$METTO_GLM_KEY"
export METTOGLM_BASE_URL="https://metto-api.com/v1"
.venv/bin/inspect eval eval_harness/multiturn_tasks.py@multiturn_profile_300_harness -T provider=glm -T model_name=glm-5.3-flash -T api_key_env=METTO_GLM_KEY -T disable_thinking=true --model openai-api/mettoglm/glm-5.3-flash --log-dir eval_harness/logs/multiturn_300_v3

# 4. 浏览器可视化回放对话轨迹
.venv/bin/inspect view --log-dir eval_harness/logs
```

部署与运维详见 [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)。
