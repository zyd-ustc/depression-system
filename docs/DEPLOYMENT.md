# RackNerd 单机部署指南（独立端口 8080）

本系统运行在 FastAPI、SQLite（开启 WAL 和外键约束）、Vue 3 静态构建和 Nginx 反向代理之上，默认对接 Metto 推理 API（`https://metto-api.com`，`deepseek-v4.1-flash`）并支持 SSE 流式输出。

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

`METTO_BASE_URL` 填写 `https://metto-api.com` 时，后端会自动补全 `/v1` 以适配 OpenAI SDK。当 `METTO_DS_KEY` 保持 `REPLACE_WITH_` 占位符或为空时，后端使用本地确定性回复。填入真实密钥后重启服务即可切换为在线模型：

```bash
sudo systemctl restart depression-system
```

## 2. Nginx 与 systemd 管理

- systemd 服务文件位于 `/etc/systemd/system/depression-system.service`。
- Nginx 站点配置位于 `/etc/nginx/sites-available/depression-system`，独立监听 8080 端口，不影响 80 端口的其他站点。
- `/api/chat/stream` 关闭了 `proxy_buffering`，普通回复按分片实时送达浏览器，高危与边界回复先在后端通过输出守卫后再发送。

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

## 3. SQLite 定时热备份

系统每日凌晨 3 点通过 [deploy/backup_sqlite.sh](../deploy/backup_sqlite.sh) 执行在线热备份，在 `/opt/depression-system/backups/` 下保留最近 14 天的快照。
