# ShopPilot

ShopPilot 是一个可离线运行的电商客服工作台。左侧以买家身份对话、上传图片、确认配单或从进度通知续办；右侧可以核对本轮调用的工具、护栏裁决和数据库变更，也可以作为坐席接管会话。仓库附带 5 个演示剧本、18 个仿真种子和 108 个固定基准场景。

## 启动工作台

在源码根目录使用 PowerShell 7。已验证的环境为 Windows、Python 3.13、Poetry 2 和 Node.js 24。首次安装依赖需要可用的包源或本地缓存。

```powershell
poetry install
npm ci --prefix web
./scripts/dev-workbench.ps1 -Offline
```

打开 [本地工作台](http://127.0.0.1:5173)，点击剧本，再从“剧本建议用语”选择第一句发送。首次打开页面只读取剧本目录；选择或重置剧本会重建当前配置的演示业务库。请使用演示数据。按 Ctrl+C 同时停止 Vite 与 FastAPI。

默认后端端口为 8000，前端端口为 5173。端口被占用时，可运行 `./scripts/dev-workbench.ps1 -Offline -BackendPort 8010 -FrontendPort 5174`。脚本先检查端口并执行 Alembic 迁移，由 Vite 将同源的 `/api` 和 `/health` 请求转发给指定后端。

后端从项目根目录读取 `.env` 和进程环境。默认业务库为 `shoppilot.db`，对话检查点为 `shoppilot_checkpoints.db`。自定义路径请分别设置 `SHOPPILOT_DB_URL` 和 `SHOPPILOT_CHECKPOINT_DB_PATH`。在线模式使用 `openai_compatible`、模型、端点与密钥，配置后启动时省略 `-Offline`。[配置项示例](.env.example)

## 一轮对话如何改变订单

```mermaid
flowchart LR
    Buyer[买家视图] -->|聊天请求| API[FastAPI]
    API --> Gate[处理权与输入护栏]
    Gate --> Graph[Supervisor 与领域任务]
    Graph --> Tools[工具授权与业务服务]
    Tools --> DB[(SQLite 业务库)]
    Graph --> Checkpoint[(对话检查点)]
    Graph --> Output[输出审查]
    Output -->|SSE| Inspector[买家回复与架构透视]
    Desk[人工坐席与事件模拟器] -->|HTTP| API
    API --> Human[人工裁决与事件处理]
    Human --> DB
    DB -->|消息、通知与快照| Inspector
```

## 验证与评测

```powershell
poetry run shoppilot-cli verify-policies
poetry run shoppilot-cli verify-guardrails
poetry run shoppilot-cli eval validate
poetry run shoppilot-cli eval validate-scenarios
poetry run shoppilot-cli eval run --scenario refund_and_recommend_alternative --offline
```

`eval validate` 检查种子集，`eval validate-scenarios` 核对固定基准与 manifest。单场离线运行使用该种子的脚本。在线双系统、每场三次的对照实验另有独立的批次、预算与报告。[消融实验复现与归档](docs/ablation-report.md)

## 分发与文档

`poetry build --format wheel` 构建 Python 1.0.0 后端包，随包提供两项 CLI 入口、迁移、规则、种子与基准数据。FastAPI 提供 HTTP/SSE 接口。双视角页面由源码工作台中的 Vite 提供。

- [五个剧本的操作步骤与观察点](docs/demo-guide.md)
- [系统架构、状态归属和接口边界](docs/architecture.md)
- [开发命令与验证约定](AGENTS.md)
- [阶段任务与发布验收记录](ShopPilot-plans/V10-L2-原子任务拆解清单.md)
