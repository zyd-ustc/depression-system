# 抑郁症辅助心理对话系统（Dialogue Harness 架构）

一个面向心理支持场景的 AI 对话与安全监控系统。系统采用 **“双层混合安全评估 + 语义驱动状态机 + 轻量 FTS5 知识检索 + SSE 流式输出”** 的 Dialogue Harness 架构，通过商业大模型 API 实现自然共情对话，并由代码级控制面严格守护临床边界与会话流程。

> 本项目仅用于心理健康辅助支持与技术演示，不能替代专业诊断、治疗或危机干预。如出现自伤、自杀或其他紧急风险，请立即联系当地急救服务或拨打全国统一心理援助热线 `12356` / `120` / `110`。

---

## 核心架构特性

- **双层混合风险护栏（Layer 1 + Layer 2A）**
  - **Layer 1 确定性硬护栏**：支持空白/零宽字符规避检测、否定词与他指保护窗口（避免来访者在回答自伤排查时因“我没有想自杀”而被误判锁死），并区分**单轮风险**与**历史峰值风险**。
  - **Layer 2A 语义评估器**：基于结构化 JSON 输出识别隐喻性风险（如“永远睡过去”“退出这个世界”）、判断当前焦点话题是否已被实质回应、动态抽取来访者背景与困扰线索，并与 Layer 1 保守融合。
- **自然可控的流式对话生成（Layer 2B）**
  - 使用标准多轮 `messages` 上下文与纯净系统提示词直接驱动 `deepseek-v4.1-flash`，支持 **SSE（`POST /api/chat/stream`）逐字流式响应**；未配置 API Key 时平滑降级为本地结构化 fallback。
  - 用户侧严格脱敏：主回复与 `safety_notice` 独立分层，不向普通用户暴露内部策略提示词或无临床依据的数值评分。
- **轻量线程安全 MiniRAG**
  - 基于 `SQLite FTS5 + jieba` 中文分词构建本地心理健康知识库索引（`data/knowledge/`），启动时自动检测与重建，无重型向量模型依赖，适合轻量 CPU 服务器稳定运行。
- **完整前后端业务闭环**
  - **用户侧**：注册/登录（HMAC 过期校验 Token）、知情同意书版本控制、多会话切换与历史加载、SSE 流式对话、分级求助热线展示、持久化会话总结页。
  - **管理员后台**：仪表盘（真实用户/会话/高危/模型与 RAG 状态统计）、会话监控（双层风险依据 + 动态侧写 + **真实强制结束会话**）、用户只读列表。

---

## 技术栈

| 模块 | 技术选型 |
| --- | --- |
| 前端 | Vue 3, TypeScript, Vite, Pinia, Ant Design Vue, Fetch SSE 流式解析 |
| 后端 | Python, FastAPI, Pydantic v2, SQLite (WAL + 外键约束) |
| 对话控制 | 双层混合 Dialogue Harness（规则护栏 + DeepSeek V4.1 Flash Evaluator/Responder） |
| 知识检索 | SQLite FTS5 + jieba（`data/knowledge/*.md`） |
| 部署方案 | 单机 Nginx + systemd（提供完整 RackNerd 部署脚本与 SQLite 热备份） |

---

## 目录结构

```text
depression-system/
├── data/knowledge/             # 唯一可信心理支持知识源 (Markdown)
├── deploy/                     # RackNerd systemd / Nginx / SQLite 热备份配置
├── docs/DEPLOYMENT.md          # RackNerd 部署文档
├── frontend/                   # Vue 3 + TypeScript 产品前端
├── scripts/
│   ├── build_knowledge_index.py # 本地 FTS5 知识库索引构建脚本
│   ├── p0_adversarial_audit.py  # 风险检测与模型联调对抗审查脚本
│   └── run_product_app.sh       # 后端启动脚本
├── src/product_app/            # FastAPI 后端与 Dialogue Harness 核心模块
│   ├── config.py               # 环境配置与生产密钥校验
│   ├── db.py                   # SQLite WAL + 外键持久化层
│   ├── security.py             # PBKDF2 密码哈希与带过期时间 HMAC Token
│   ├── schemas.py              # 用户侧脱敏与管理侧数据模型
│   ├── risk.py                 # Layer 1 规则护栏（否定保护 + 保守融合）
│   ├── topics.py               # 预热/计划话题状态机与动态侧写
│   ├── stop.py                 # 对话收束与高危覆盖逻辑
│   ├── safety_notice.py        # 分级安全提示与求助热线生成
│   ├── mini_rag.py             # 线程安全 FTS5 MiniRAG
│   ├── deepseek_client.py      # Layer 2 语义评估器与流式回复器
│   └── main.py                 # FastAPI 路由与 SSE 接口
└── tests/                      # pytest 自动化测试套件
```

---

## 快速开始（本地开发）

### 1. 安装后端依赖并启动

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 可选：配置 DeepSeek API Key（不配置时自动走本地结构化 fallback）
export DEEPSEEK_API_KEY="sk-..."
export DEEPSEEK_MODEL="deepseek-v4.1-flash"

PYTHONPATH=src uvicorn product_app.main:app --host 127.0.0.1 --port 8000
```

### 2. 启动前端

```bash
npm --prefix frontend install
npm --prefix frontend run dev -- --host 127.0.0.1 --port 5173
```

### 3. 运行测试与对抗审查

```bash
.venv/bin/pytest -v
PYTHONPATH=src .venv/bin/python scripts/p0_adversarial_audit.py
npm --prefix frontend run build
```

---

## 常用环境变量

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `APP_ENV` | `development` | 设为 `production` 时强制校验强密钥与管理员密码 |
| `APP_SECRET` | 开发默认值 | Token HMAC 签名密钥 |
| `ADMIN_USERNAME` / `ADMIN_PASSWORD` | `admin` / `admin123456` | 管理员账号凭据 |
| `DEEPSEEK_API_KEY` | 空 | DeepSeek API Key |
| `DEEPSEEK_MODEL` | `deepseek-v4.1-flash` | 对话与评估模型名 |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | OpenAI-compatible 接口地址 |
| `PRODUCT_DB_PATH` | `data/product_app.sqlite3` | SQLite 数据库路径 |
| `MINI_RAG_ENABLED` | `1` | 是否启用轻量 FTS5 知识检索 |

详细服务器部署步骤见 [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)。
