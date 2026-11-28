# RackNerd 单机部署指南（独立端口 8080）

本系统采用轻量级 **FastAPI + SQLite (WAL + 外键约束) + Vue 3 静态构建 + Nginx 反向代理** 架构，适配 **Metto 推理 API (`https://metto-api.com`, `deepseek-v4.1-flash`)** 并支持 SSE 流式输出。

---

## 1. 环境变量配置（`/opt/depression-system/.env.product`）

```bash
APP_ENV=production
APP_SECRET=已自动生成的32位以上随机密钥
CONSENT_VERSION=v1.0
TOKEN_EXPIRE_HOURS=168

ADMIN_USERNAME=admin
ADMIN_PASSWORD=强管理员密码

# Metto 推理 API 配置（同时兼容 DEEPSEEK_BASE_URL / DEEPSEEK_API_KEY）
METTO_BASE_URL=https://metto-api.com
METTO_DS_KEY=REPLACE_WITH_METTO_DS_KEY
DEEPSEEK_MODEL=deepseek-v4.1-flash
DEEPSEEK_TIMEOUT_SECONDS=60

PRODUCT_DB_PATH=/opt/depression-system/data/product_app.sqlite3
MINI_RAG_ENABLED=1
HOST=127.0.0.1
PORT=8000
```

> 说明：
> - `METTO_BASE_URL` 可填 `https://metto-api.com`（不带 `/v1`），后端会自动规范化为 `https://metto-api.com/v1` 以适配 OpenAI SDK。
> - 当 `METTO_DS_KEY` 保持 `REPLACE_WITH_...` 占位符或为空时，系统自动走本地结构化 fallback；填入真实 Key 并重启服务即可切换到在线模型：
>   ```bash
>   sudo systemctl restart depression-system
>   ```

---

## 2. Nginx 与 systemd 管理

- systemd 服务文件：`/etc/systemd/system/depression-system.service`
- Nginx 站点配置：`/etc/nginx/sites-available/depression-system`（独立监听 `8080` 端口，不影响 80 端口其他站点）
- `/api/chat/stream` 已关闭 `proxy_buffering`，确保 SSE 打字机流式输出实时送达浏览器。

常用运维命令：

```bash
# 查看运行状态与日志
systemctl status depression-system
journalctl -u depression-system -f

# 修改 .env.product 后重启生效
systemctl restart depression-system

# 验证健康检查
curl -fsS http://127.0.0.1:8080/api/health
```

---

## 3. SQLite 定时热备份

每日凌晨 3 点通过 [deploy/backup_sqlite.sh](../deploy/backup_sqlite.sh) 执行在线热备份，保留最近 14 天快照于 `/opt/depression-system/backups/`。
