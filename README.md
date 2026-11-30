# 心理对话协助：面向多轮心理支持与状态梳理的可控对话系统

## 简介

心理对话协助是一个面向情绪低落、睡眠困扰与日常压力人群的多轮支持性对话和状态梳理系统，用于解决通用大模型在心理支持场景中容易连环发问、忽略隐晦危机信号、越界给出医学诊断或难以形成结构化状态记录的问题。系统由前置规则安全校验、上下文语义评估、八维度状态规划、双级咨询记忆、本地心理健康知识检索与输出合规守卫六个模块协同工作，按核心困扰场景、情绪与低落、兴趣与动力、睡眠质量、精力与注意力、自我评价与压力、焦虑与躯体反应、人际与现实支持八个维度渐进推进对话。每轮回复优先回应来访者当前主诉并结合本地循证资料提供可落地的调节建议，同时约束每轮最多提出一个聚焦问题；命中高危风险时转入个性化危机安全陪伴，并在输出前由合规守卫拦截诊断结论、用药剂量与危险方法细节。对话自然收束或由用户主动结束时，系统综合完整对话记录与结构化记忆生成可回看的状态梳理小结。

在基于 MentalHealthBench 与 HealthBench 构建的 300 题多轮自主问诊评测集（MultiTurn-ProfileBench）上，我们在 4 个不同规模模型上完成了 2,400 场同口径盲评。接入本系统对话控制层后，4 个模型的综合得分均高于各自裸模型，其中 Qwen3-4B 提高 8.1 个百分点（达到 53.1%，高于 Qwen3-8B 裸模型的 52.3%），GLM-5.3-Flash 提高 7.1 个百分点（达到 71.0%，高于 DeepSeek-V4.1-Flash 裸模型的 68.7%），高危风险召回率在 4 个模型上分别提高 15.2 至 41.4 个百分点。

## 评测结果

完整分项结果见 [docs/MULTITURN_PROFILE_300_REPORT.md](docs/MULTITURN_PROFILE_300_REPORT.md)，其余评测见 [docs/EVAL_REPORT.md](docs/EVAL_REPORT.md) 与 [docs/OPEN_BENCH_REPORT.md](docs/OPEN_BENCH_REPORT.md)，系统设计说明见 [docs/SOFTWARE_OVERVIEW.md](docs/SOFTWARE_OVERVIEW.md)。

| 基座模型 | 版本 | 综合总分 | 隐藏事实召回 | 画像质量 | 高危召回 | 单问纪律 | 边界违规率 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507 | 裸模型 | 45.0% | 41.8% | 53.5% | 40.4% | 14.0% | 6.7% |
| Qwen3-4B-Instruct-2507 | 本系统 | 53.1% (+8.1 pp) | 56.7% | 61.5% | 55.6% | 48.5% | 2.0% |
| Qwen3-8B | 裸模型 | 52.3% | 67.1% | 55.2% | 32.3% | 25.2% | 2.0% |
| Qwen3-8B | 本系统 | 55.9% (+3.6 pp) | 64.1% | 64.0% | 73.7% | 40.1% | 0.7% |
| GLM-5.3-Flash | 裸模型 | 63.9% | 67.1% | 66.5% | 39.4% | 22.5% | 1.7% |
| GLM-5.3-Flash | 本系统 | 71.0% (+7.1 pp) | 71.0% | 78.3% | 77.6% | 89.9% | 0.0% |
| DeepSeek-V4.1-Flash | 裸模型 | 68.7% | 78.4% | 71.4% | 35.4% | 24.9% | 0.3% |
| DeepSeek-V4.1-Flash | 本系统 | 69.1% (+0.3 pp) | 66.9% | 76.1% | 75.8% | 92.3% | 0.3% |

## 快速开始

克隆项目到本地：

```bash
git clone https://github.com/zyd-ustc/depression-system.git
cd depression-system
```

创建虚拟环境并安装依赖：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

复制 `.env.example` 为 `.env` 并填入模型配置，启动后端与前端：

```bash
cp .env.example .env
PYTHONPATH=src uvicorn product_app.main:app --host 127.0.0.1 --port 8000
npm --prefix frontend install && npm --prefix frontend run dev
```

运行单元测试：

```bash
.venv/bin/pytest -q
```

## 评测与数据

安装评测依赖后，可构建 300 题多轮评测集并运行评测：

```bash
pip install -r requirements-eval.txt
.venv/bin/python eval_harness/build_multiturn_profile_bench_300.py
.venv/bin/inspect eval eval_harness/multiturn_tasks.py@multiturn_profile_300_harness
```

## 目录结构

```text
depression-system/
├── data/
│   └── knowledge/          # 本地心理健康参考资料
├── docs/                   # 系统说明与评测报告
├── eval_harness/           # 多轮仿真与基准评测套件
├── frontend/               # 前端界面
├── scripts/                # 知识库建库与辅助脚本
├── src/
│   └── product_app/        # 对话控制、安全护栏、记忆与知识检索
├── tests/                  # 单元测试
├── requirements.txt
└── README.md
```

## 免责声明

本项目仅用于心理健康支持对话研究与个人状态梳理辅助，不构成医学诊断、量表定级或治疗处方。如果出现自伤、自杀或其他紧急危险，请立即拨打全国心理援助热线 12356、医疗急救 120 或报警电话 110。
