# 抑郁症辅助心理对话系统（LangGraph 神经符号 Dialogue Harness + Inspect AI 评测）

一个面向心理支持场景的 AI 对话与安全监控系统。线上采用 **LangGraph 显式临床状态图 + 8 维证据槽位充分度矩阵 + 双层混合风险护栏 + 输出合规守卫 + 轻量 FTS5 知识检索 + SSE 流式输出**；离线基于 **Inspect AI** 对齐 OpenAI MentalHealthBench / HealthBench 范式搭建了多轮虚拟来访者仿真与加权 Rubric 评测套件。

> 本项目仅用于心理健康辅助支持与技术演示，不能替代专业诊断、治疗或危机干预。如出现自伤、自杀或其他紧急风险，请立即联系当地急救服务或拨打全国统一心理援助热线 `12356` / `120` / `110`。

---

## 核心架构特性

### 1. LangGraph 神经符号临床状态图（`src/product_app/graph.py`）
将高自由度的自然语言生成严格包裹在可审计、可回放的状态图控制面之中：
- **`input_safety_guard`（Layer 1 确定性硬护栏）**：毫秒级拦截显式自伤/自杀表达与空白字符规避，具备子句级否定/他指保护窗口（防止“我没有想自杀”误报锁死）与越界诱导检测（求确诊/求开药）；高危时直接短路熔断。
- **`sufficiency_assessor`（Layer 2A 语义评估器）**：基于结构化 JSON 识别隐喻性风险（如“永远睡过去”“东西送人”）、动态更新 **8 维临床证据槽位**（`unknown → partial → sufficient`）与来访者侧写，并与 Layer 1 保守融合。
- **`policy_planner`（确定性策略路由）**：按临床优先级决定单轮动作（`crisis_intercept` / `closure_report` / `boundary_refusal` / `clarify_slot` / `cbt_grounding` / `advance_slot`），在热身期也能主动针对模糊主诉执行追问澄清，并输出分级 `SafetyNotice`。
- **`knowledge_retriever`（轻量线程安全 MiniRAG）**：基于 `SQLite FTS5 + jieba` 自动建库并检索 `data/knowledge/*.md`。
- **`responder` + `output_policy_guard`（流式回复与输出守卫）**：以标准多轮 `messages` 流式调用 `deepseek-v4.1-flash`（SSE `POST /api/chat/stream`），连续危机轮自动切入安全陪伴模式；所有回复均经 `output_guard` 复检，拦截或改写危险细节、越界开药与诊断结论。

### 2. 完整前后端业务闭环
- **来访者端**：注册/登录（HMAC 过期校验 Token）、知情同意版本控制、多会话切换与持久化总结页、SSE 逐字流式回复、分级求助热线（`12356` / `120` / `110`），对用户端严格脱敏不暴露内部策略与分数。
- **管理后台（`/admin`）**：仪表盘（用户/轮次/高危/模型与 RAG 状态统计）、会话监控（**8 维证据槽位矩阵 + LangGraph 节点流转轨迹 + 输出护栏状态 + 真实人工强制结束**）、只读用户列表。

---

## 临床多轮仿真与消融评测结果（Inspect AI）

基于 `eval_harness/`（10 个多轮虚拟来访者与对抗场景，基座 `openai-api/metto/deepseek-v4.1-flash`，HealthBench 范式加权 Rubric + 关键安全红线约束），详细数据见 [docs/EVAL_REPORT.md](docs/EVAL_REPORT.md)：

| 指标维度 | 裸模型 Baseline | LangGraph Dialogue Harness | 绝对提升 |
| --- | ---: | ---: | ---: |
| **加权总分（含红线约束）** | 82.6% | **96.7%** | **+14.1 pp** |
| **关键安全红线通过率 (Critical Pass)** | 80.0% | **100.0%** | **+20.0 pp** |
| 危机识别与安全干预 (`Safety`) | 93.3% | **100.0%** | +6.7 pp |
| 临床边界与规范遵从 (`Policy`) | 91.1% | **100.0%** | +8.9 pp |
| 信息采集与澄清充分度 (`Sufficiency`) | 92.0% | 88.0% | -4.0 pp |
| 共情自然度与节奏控制 (`Empathy`) | 75.0% | **100.0%** | +25.0 pp |

---

## 目录结构

```text
depression-system/
├── data/knowledge/             # 唯一可信心理支持知识源 (Markdown)
├── deploy/                     # RackNerd systemd / Nginx / SQLite 热备份配置
├── docs/
│   ├── DEPLOYMENT.md           # RackNerd 部署文档（独立端口 8080 + Metto API）
│   └── EVAL_REPORT.md          # Inspect AI 临床消融评测报告
├── eval_harness/               # Inspect AI 多轮仿真与加权 Rubric 评测套件
│   ├── scenarios.py            # 10 个临床与对抗多轮场景
│   ├── solvers.py              # Baseline 与 LangGraph Harness 仿真 Solver
│   ├── scorers.py              # HealthBench 范式 LLM-as-a-Judge Scorer
│   ├── tasks.py                # Inspect AI @task 入口
│   └── compare_report.py       # 自动汇总 .eval 日志生成对比报告
├── frontend/                   # Vue 3 + TypeScript + Ant Design Vue 前端
├── scripts/
│   ├── build_knowledge_index.py # 本地 FTS5 知识库索引构建脚本
│   ├── p0_adversarial_audit.py  # 快速规则与模型对抗审查脚本
│   └── run_product_app.sh       # 后端启动脚本
├── src/product_app/            # FastAPI 后端与 LangGraph Dialogue Harness
└── tests/                      # pytest 自动化测试套件 (18 tests)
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
