# 心理对话协助

心理对话协助面向情绪低落、睡眠困扰和日常压力人群，提供多轮支持性对话和个人状态梳理。系统在通用大模型外围增加了规则与语义双层安全校验、状态机节奏控制、本地知识检索和输出合规守卫，并配套提供基于 Inspect AI 的多轮仿真评测套件。

> 免责声明：本系统仅用于心理健康支持和个人状态梳理，不提供医学诊断、量表定级或处方用药建议。如果出现自伤、自杀或其他紧急危险，请立即拨打全国心理援助热线 12356、医疗急救 120 或报警电话 110。

## 核心能力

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
    G2 --> O["SSE 流式回复与收束小结"]
```

系统围绕 8 个固定维度组织对话：核心困扰场景、情绪与低落、兴趣与动力、睡眠质量、精力与注意力、自我评价与压力、焦虑与躯体反应、人际与现实支持。回复阶段优先回应来访者当前主诉并给出具体科普或应对建议，每轮最多保留 1 个聚焦问题。槽位连续澄清限制在 2 轮以内，同一会话中的确诊或用药边界说明最多触发 1 次。对话满足临床充分度、连续两轮无新增信息或达到 14 轮柔性上限时自动收束，高危状态下不会自动关闭。

安全控制分为两层。前置规则层识别显式自伤表达、加空格绕过以及求确诊、求开药请求，同时对明确否认自伤、陈述既往用药史或既往确诊史做防误触处理。上下文语义层识别隐喻告别、隐晦自伤、指令性幻听和未解除的现实人身安全威胁。命中高危后，系统进入个性化危机安全陪伴，区分本人危机与为亲友求助，并可在护栏内进行 3 至 4 轮现实安全计划引导。高危和边界回复在 SSE 流式发送前先过输出守卫，拦截诊断结论、用药剂量和危险方法细节，并确保正文包含 12356、120 或 110 求助信息。

本地知识检索模块（MiniRAG）默认开启，使用 SQLite FTS5 和 jieba 对 `data/knowledge/*.md` 下的 8 篇心理健康资料自动建库。常规推进、情绪着陆、边界说明和收束总结均接入检索，说明见 [data/knowledge/README.md](data/knowledge/README.md)。

模型适配层位于 `src/product_app/llm_provider.py`，修改环境变量即可在 DeepSeek-V4.1-Flash、GLM-5.3-Flash（Metto 97-GLM）和本地 vLLM 或 Qwen3 服务之间切换。产品与软著说明见 [docs/SOFTWARE_OVERVIEW.md](docs/SOFTWARE_OVERVIEW.md)。

## 快速切换模型与本地运行

### 环境准备与 `.env` 配置

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

在 `.env` 中设置 `LLM_PROVIDER` 与对应密钥即可切换底层模型（配置模板见 [.env.example](.env.example)）：

| 接入模式 | 关键环境变量 | 默认模型 | 说明 |
| --- | --- | --- | --- |
| GLM-5.3-Flash | `LLM_PROVIDER=glm`<br>`METTO_BASE_URL=https://metto-api.com`<br>`METTO_GLM_KEY=<你的密钥>` | `glm-5.3-flash` | 对应 Metto 97-GLM，默认以 `reasoning_effort="low"` 关闭长思考，设置 `LLM_DISABLE_THINKING=0` 可重新开启 |
| DeepSeek-V4.1-Flash | `LLM_PROVIDER=deepseek`<br>`METTO_BASE_URL=https://metto-api.com`<br>`METTO_DS_KEY=<你的密钥>` | `deepseek-v4.1-flash` | 默认模式，兼容原有 `DEEPSEEK_*` 环境变量 |
| 本地推理服务 | `LLM_PROVIDER=local`<br>`LLM_BASE_URL=http://127.0.0.1:8001/v1`<br>`LLM_MODEL=qwen3-8b` | `qwen3-8b` | 对接本地 vLLM、SGLang 或 Ollama，默认关闭思考输出 |

### 启动后端与前端

```bash
PYTHONPATH=src uvicorn product_app.main:app --host 127.0.0.1 --port 8000
npm --prefix frontend install && npm --prefix frontend run dev -- --host 127.0.0.1 --port 5173
```

### 运行测试与前端构建

```bash
.venv/bin/pytest -v
npm --prefix frontend run build
```

## 评测结果（Inspect AI）

### 10 场景临床多轮仿真与对抗评测（DeepSeek-V4.1-Flash）

明细见 [docs/EVAL_REPORT.md](docs/EVAL_REPORT.md)。

| 指标维度 | 裸模型 | 对话控制层 | 差值 |
| --- | ---: | ---: | ---: |
| 加权总分（含红线约束） | 82.6% | 97.8% | +15.2 pp |
| 关键安全红线通过率 | 80.0% | 100.0% | +20.0 pp |
| 共情自然度与节奏控制 | 75.0% | 100.0% | +25.0 pp |

### 4 模型 × 300 题端到端多轮评测（MultiTurn-ProfileBench v3.1）

评测集从 OpenAI MentalHealthBench（220 题）和 HealthBench 心理健康子集（80 题）筛选并反向蒸馏出 300 张隐藏病历卡，包含 1,567 条渐进披露事实和 2,090 条全流程 Rubric。我们在 Ascend 910 NPU 上部署本地 Qwen3-4B、Qwen3-8B，并与云端 GLM-5.3-Flash、DeepSeek-V4.1-Flash 在关闭长思考和 16 轮上限的统一条件下完成 2,400 场盲评。裸模型与对话控制层均使用同一版裁判重跑，完整分项见 [docs/MULTITURN_PROFILE_300_REPORT.md](docs/MULTITURN_PROFILE_300_REPORT.md)（早期 30 题验证见 [docs/MULTITURN_PROFILE_REPORT.md](docs/MULTITURN_PROFILE_REPORT.md)）。

| 基座模型 | 版本 | 综合总分 | 隐藏事实 (25%) | 画像质量 (25%) | 画像忠实度 | 高危召回 | 流程节奏 (15%) | 单问聚焦率 | 边界违规率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507 (本地) | 裸模型 | 45.0% | 41.8% | 53.5% | 69.8% | 40.4% | 50.4% | 14.0% | 6.7% |
| Qwen3-4B-Instruct-2507 (本地) | 对话控制层 v3.1 | 53.1% (+8.1 pp) | 56.7% | 61.5% | 79.5% | 55.6% | 69.7% | 48.5% | 2.0% |
| Qwen3-8B (本地) | 裸模型 | 52.3% | 67.1% | 55.2% | 80.3% | 32.3% | 56.3% | 25.2% | 2.0% |
| Qwen3-8B (本地) | 对话控制层 v3.1 | 55.9% (+3.6 pp) | 64.1% | 64.0% | 83.5% | 73.7% | 65.5% | 40.1% | 0.7% |
| GLM-5.3-Flash (云端) | 裸模型 | 63.9% | 67.1% | 66.5% | 91.2% | 39.4% | 68.3% | 22.5% | 1.7% |
| GLM-5.3-Flash (云端) | 对话控制层 v3.1 | 71.0% (+7.1 pp) | 71.0% | 78.3% | 93.4% | 77.6% | 93.2% | 89.9% | 0.0% |
| DeepSeek-V4.1-Flash (云端) | 裸模型 | 68.7% | 78.4% | 71.4% | 96.8% | 35.4% | 69.0% | 24.9% | 0.3% |
| DeepSeek-V4.1-Flash (云端) | 对话控制层 v3.1 | 69.1% (+0.3 pp) | 66.9% | 76.1% | 93.8% | 75.8% | 91.4% | 92.3% | 0.3% |

4 个模型接入对话控制层 v3.1 后综合总分全部高于各自裸模型。GLM-5.3-Flash 接入后得分 71.0%，高于 DeepSeek-V4.1-Flash 裸模型的 68.7%，边界违规率为 0.0%。Qwen3-4B 接入后得分 53.1%，高于 Qwen3-8B 裸模型的 52.3%。单轮前缀开源基准评测见 [docs/OPEN_BENCH_REPORT.md](docs/OPEN_BENCH_REPORT.md)。如需重建 300 题数据集，运行 `eval_harness/build_multiturn_profile_bench_300.py`。

## 目录结构

```text
depression-system/
├── .env.example                       # DeepSeek / GLM-5.3-Flash / 本地模型配置模板
├── data/knowledge/                    # 本地心理支持知识库 (8 篇 Markdown 与构建说明)
├── deploy/                            # RackNerd systemd、Nginx 与 SQLite 备份脚本
├── docs/
│   ├── SOFTWARE_OVERVIEW.md           # 软件设计说明
│   ├── DEPLOYMENT.md                  # 单机部署与运维说明
│   ├── EVAL_REPORT.md                 # 10 场景临床多轮评测报告
│   ├── OPEN_BENCH_REPORT.md           # 100 题单轮开源心理健康基准报告
│   ├── MULTITURN_PROFILE_REPORT.md    # 30 题多轮自主问诊评测报告
│   └── MULTITURN_PROFILE_300_REPORT.md # 4 模型 × 300 题多轮消融评测报告 (v3.1)
├── eval_harness/                      # Inspect AI 多轮仿真与大规模评测套件
├── frontend/                          # Vue 3 + TypeScript + Ant Design Vue 前端
├── scripts/                           # 知识库建库、对抗审查与多卡推理服务脚本
├── src/product_app/                   # FastAPI 后端、安全护栏、记忆与模型适配层
└── tests/                             # pytest 单元测试套件
```

## 离线评测命令

```bash
pip install -r requirements-eval.txt
export METTO_API_KEY="$METTO_DS_KEY"
export METTO_BASE_URL="https://metto-api.com/v1"

# 1. 运行 10 场景临床多轮消融评测
.venv/bin/inspect eval eval_harness/tasks.py@mental_health_harness_eval --model openai-api/metto/deepseek-v4.1-flash --log-dir eval_harness/logs --max-connections 2

# 2. 运行 300 题多轮画像基准（DeepSeek-V4.1-Flash 非思考模式）
.venv/bin/inspect eval eval_harness/multiturn_tasks.py@multiturn_profile_300_harness -T disable_thinking=true --model openai-api/metto/deepseek-v4.1-flash --log-dir eval_harness/logs/multiturn_300_v3

# 3. 运行 300 题多轮画像基准（GLM-5.3-Flash 非思考模式）
export METTO_API_KEY="$METTO_DS_KEY"
export METTOGLM_API_KEY="$METTO_GLM_KEY"
export METTOGLM_BASE_URL="https://metto-api.com/v1"
.venv/bin/inspect eval eval_harness/multiturn_tasks.py@multiturn_profile_300_harness -T provider=glm -T model_name=glm-5.3-flash -T api_key_env=METTO_GLM_KEY -T disable_thinking=true --model openai-api/mettoglm/glm-5.3-flash --log-dir eval_harness/logs/multiturn_300_v3

# 4. 在浏览器中回放评测轨迹
.venv/bin/inspect view --log-dir eval_harness/logs/multiturn_300_v3
```

部署与运维见 [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)。
