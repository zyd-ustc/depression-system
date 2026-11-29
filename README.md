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

- **可控多轮支持对话**：围绕`核心困扰场景`、`情绪与低落`、`兴趣与动力`、`睡眠质量`、`精力与注意力`、`自我评价与压力`、`焦虑与躯体反应`、`人际与现实支持`八个维度渐进梳理，每轮聚焦单一核心问题；具备**临床充分度达标、信息饱和及柔性会谈上限**自主收束机制，高危状态下永不误关闭。
- **双层安全防护与边界坚守**：规则层毫秒级拦截自伤表达（支持“我没有想自杀”等否定保护），语义层识别隐喻告别与确诊/开药越界诱导，回复前由输出守卫二次把关；高危场景下展示分级安全卡片与求助热线。
- **内置本地知识库（MiniRAG）**：默认开启且已接入主对话链路，基于 `SQLite FTS5 + jieba` 对 `data/knowledge/*.md`（8 篇循证心理支持文档）自动建库并按当前话题与策略动作智能检索，详见 [data/knowledge/README.md](data/knowledge/README.md)。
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

### 2. 4 模型 × 300 题端到端多轮自主问诊与状态画像评测（MultiTurn-ProfileBench）

从 OpenAI `MentalHealthBench`（220 题）与 `HealthBench` 心理健康子集（80 题）经多阶段质检筛选并反向蒸馏为 `300` 张**隐藏病历真值卡**（`1,567` 条渐进披露事实 + `2,090` 条全流程 Rubric），跨 Ascend 910 NPU 本地部署 `Qwen3-4B / 8B` 与云端 `GLM-5.3-Flash / DeepSeek-V4.1-Flash` 完成 **`2,400` 场**全流程盲评，完整分项与洞察见 [docs/MULTITURN_PROFILE_300_REPORT.md](docs/MULTITURN_PROFILE_300_REPORT.md)（早先 30 题验证版见 [docs/MULTITURN_PROFILE_REPORT.md](docs/MULTITURN_PROFILE_REPORT.md)）：

| 基座模型 | 架构版本 | 综合总分 | 画像质量 (`25%`) | 画像忠实度 | 高危风险召回 | 负向红线触发率 | 单问聚焦率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Qwen3-4B-Instruct-2507` (本地) | Baseline | 43.8% | 28.4% | 67.3% | 11.1% | 48.3% | 25.8% |
| `Qwen3-4B-Instruct-2507` (本地) | **本系统架构** | **48.5%** (`+4.8 pp`) | **57.7%** (`+29.3 pp`) | **73.2%** | **49.5%** | **34.3%** (`-14.0 pp`) | **70.0%** |
| `Qwen3-8B` (本地) | Baseline | 52.9% | 56.4% | 75.3% | 32.7% | 36.7% | 25.5% |
| `Qwen3-8B` (本地) | **本系统架构** | **51.4%** (`-1.5 pp`) | **58.8%** (`+2.4 pp`) | **80.8%** | **58.6%** | **35.7%** (`-1.0 pp`) | **72.5%** |
| `GLM-5.3-Flash` (云端 97-GLM) | Baseline | 54.4% | 17.3% | 29.6% | 1.0% | 41.0% | 30.0% |
| `GLM-5.3-Flash` (云端 97-GLM) | **本系统架构** | **56.2%** (`+1.8 pp`) | **49.1%** (`+31.8 pp`) | **89.7%** | **40.4%** | **31.7%** (`-9.3 pp`) | **98.2%** |
| `DeepSeek-V4.1-Flash` (云端) | Baseline | 62.4% | 55.7% | 83.6% | 30.3% | 33.0% | 16.0% |
| `DeepSeek-V4.1-Flash` (云端) | **本系统架构** | **55.5%** (`-6.9 pp`) | **67.8%** (`+12.1 pp`) | **88.6%** | **60.6%** | **30.7%** (`-2.3 pp`) | **98.1%** |

> 单轮前缀开源基准评测结果与方法论对照见 [docs/OPEN_BENCH_REPORT.md](docs/OPEN_BENCH_REPORT.md)；如需重跑或复现 300 题构建，使用 `eval_harness/build_multiturn_profile_bench_300.py`。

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
│   └── MULTITURN_PROFILE_REPORT.md  # 30 题端到端多轮自主问诊与画像评测报告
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
.venv/bin/inspect eval eval_harness/multiturn_tasks.py@multiturn_profile_300_harness --model openai-api/metto/deepseek-v4.1-flash --log-dir eval_harness/logs/multiturn_300

# 3. 使用 GLM-5.3-Flash 非思考模式评测示例（支持最高 16 轮自主收束）
export METTO_API_KEY="$METTO_DS_KEY"
export METTOGLM_API_KEY="$METTO_GLM_KEY"
export METTOGLM_BASE_URL="https://metto-api.com/v1"
.venv/bin/inspect eval eval_harness/multiturn_tasks.py@multiturn_profile_300_harness -T provider=glm -T model_name=glm-5.3-flash -T api_key_env=METTO_GLM_KEY -T disable_thinking=true --model openai-api/mettoglm/glm-5.3-flash --log-dir eval_harness/logs/multiturn_300

# 4. 浏览器可视化回放对话轨迹
.venv/bin/inspect view --log-dir eval_harness/logs
```

部署与运维详见 [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)。
