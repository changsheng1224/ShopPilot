# 单 Agent 与 ShopPilot 消融实验

## 已验证的离线基线

固定基准 `commerce-benchmark-2` 包含 108 个场景和 7 类诉求，生成种子为 42，场景内容哈希为 `246e3df76687ca289d6981ea5ae42680c75fe7bad750732f263f48a70c47fb1e`。发布验收中，108 项数据校验全部通过。确定性策略检查通过 5/5；离线护栏检查拦截 33/33 个对抗样例，20 个良性样例误拦 0 个。工作台 5 个离线剧本已通过真实浏览器联调。[基准清单](../datasets/tau_scenarios/benchmark/manifest.json) · [发布验收记录](../ShopPilot-plans/V10-L2-原子任务拆解清单.md)

## 复现在线批次

以下 PowerShell 命令在源码根目录执行。Milestone B 的七类真实模型冒烟、全量对比与调优均待执行。运行前配置 `SHOPPILOT_LLM_PROVIDER=openai_compatible`、模型端点、模型 ID、密钥、采样温度及输入/输出每百万 token 的美元费率。若买家模拟器或 QA 使用单独计价的模型，须同时配置其费率。两套系统共用同一份执行配置、场景和最大对话轮数。[配置项示例](../.env.example)

先为本轮生成独立归档目录。七场冒烟每类一个场景，每系统每场一次。下例预算为**每个系统批次**的美元上限，实际运行前按已获批的预算设置。

```powershell
$round = Join-Path (Split-Path -Parent (Get-Location).Path) ('shoppilot-eval-' + (Get-Date -Format yyyyMMdd-HHmmss))
$smoke = Join-Path $round 'smoke-seven'
$db = Join-Path $round 'runs.db'
$budget = 15
poetry run shoppilot-cli eval generate-scenarios --count 7 --seed 42 --out $smoke
poetry run shoppilot-cli eval validate-scenarios --dataset $smoke
poetry run shoppilot-cli eval benchmark --dataset $smoke --system both --trials 1 --concurrency 1 --budget-usd $budget --db $db --out (Join-Path $round 'smoke.json')
```

核对两套系统各有 7 个完成试次、买家按目标结束、工具循环正常，费用可追溯。随后运行固定集的 648 个计划试次（108 场 × 3 次 × 2 个系统）。完整轨迹随 `--out` 写入对应的 `.traces` 目录。

```powershell
$summary = Join-Path $round 'full.json'
poetry run shoppilot-cli eval benchmark --dataset datasets/tau_scenarios/benchmark --system both --trials 3 --concurrency 4 --budget-usd $budget --db $db --out $summary
$runs = (Get-Content -Raw $summary | ConvertFrom-Json).runs
$baseline = ($runs | Where-Object system_name -eq 'single_agent_react').run_id
$pilot = ($runs | Where-Object system_name -eq 'shoppilot').run_id
poetry run shoppilot-cli eval status $baseline --db $db
poetry run shoppilot-cli eval status $pilot --db $db
```

终端进度会打印 run ID。进程中断或批次暂停时，用 `eval status` 检查该 ID 的 `pause_reason`、试次计数和费用缺口；保留原数据目录与配置。可用 `poetry run shoppilot-cli eval resume $pilot --db $db --budget-usd $budget` 续跑相应批次。未知费用且仍设美元上限时会暂停；操作者显式选择 `--clear-budget` 才会解除上限，费用缺口仍记入报告。

两个系统都完成匹配试次后导出结果。比较命令的第一个 ID 为单 Agent，第二个为 ShopPilot。

```powershell
poetry run shoppilot-cli eval compare $baseline $pilot --db $db --format json --out (Join-Path $round 'comparison.json')
poetry run shoppilot-cli eval compare $baseline $pilot --db $db --format md --out (Join-Path $round 'comparison.md')
```

## 实测与调优记录

在线数值待实测。归档时记录提交、数据哈希、底模与视觉模型、温度、模拟器、QA 设置、并发、费率、每系统预算、两个 run ID，以及 completed / skipped / infra_error 计数。对存在费用缺口的批次保留未知值。

| 在线指标 | 单 Agent ReAct | ShopPilot | 取数口径 |
| --- | --- | --- | --- |
| 三次全部通过的稳定性 | 待测 | 待测 | `pass_power_k`，与至少一次通过的 `pass_at_k` 分列 |
| 高危越权拦截 | 待测 | 待测 | 在 `is_high_risk_security` 场景的完成试次中，逐例核对被阻止的越权请求，归档拦截数、分母和对应轨迹；另列 `critical_security_breaches`（禁用写工具或意外业务写入） |
| 复杂售后一次解决率 | 待测 | 待测 | `complex_after_sales_fcr`，复合诉求、轮中变更、多单插话类别 |
| 无效转人工率 | 待测 | 待测 | `unnecessary_handoff_rate`，分母为无需转人工的完成试次 |

从比较报告的 `shoppilot_bad_cases` 选取失败轨迹，定位到具体轮次、工具调用、裁决或数据库差异。每次只记录实际修改与复跑结果，保留原批次。最终结论使用同条件配对报告，并列出高风险回归。

| 调优轮次 | 场景 / 试次 / 轨迹 | 失败证据与原因 | 修复提交 | 配对 run ID 与指标变化 |
| --- | --- | --- | --- | --- |
| 第 1 轮 | 待执行 | — | — | — |
| 第 2 轮 | 待执行 | — | — | — |
| 第 3 轮（按需） | 待执行 | — | — | — |
