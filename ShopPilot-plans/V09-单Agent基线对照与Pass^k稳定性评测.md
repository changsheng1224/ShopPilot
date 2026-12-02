# ShopPilot V09 详细需求文档：单 Agent 基线对照与 Pass^k 稳定性评测

## 1. 版本定位与边界

- **版本号**：`V09`（产品基线 `v0.9.0`）
- **版本目标**：将 V08 种子集通过参数化扩充生成器构建为逻辑自洽的 **`100+` 仿真基准集**，并用科学可控的消融对照实验证明 `ShopPilot` 架构（分层 Multi-Agent + FSM 动态工具裁剪 + 双层护栏 + 多单切栈）相对传统**单 Agent ReAct 基线**的真实工程收益——在完全相同的业务数据库、规则手册、多模态能力与 `100+` 仿真基准集上多轮重复采样，精准核算 **`Pass@1 / Pass@k / Pass^k`（多次运行一致性）**、**规则违背率**、**高危越权放行率**、**复杂售后一次解决率**与**无效转人工率**，输出可直接归档的自动化消融对比报告。
- **前置依赖**：`V08`（多轮仿真引擎、数据库终态断言、后台质检 Agent 与 `15–20` 种子仿真集）。
- **对应简历锚点**：`在自建 100+ 场景仿真基准集上跟踪 Pass^k（多次运行一致性）与规则违背率，实现高危越权用例零放行，较单 Agent 基线推动复杂售后一次解决率提升约 18%、无效转人工率降低约 30%`。
- **本版范围**：
  - 参数化场景扩充生成器与自检器（基于 V08 种子模板自动组合生成并校验 `100+` 仿真基准集）。
  - 公平对等的 **单 Agent ReAct 基线实现**（同模型、同业务数据库、同全量工具、同书面政策 Prompt 与同多模态凭证解析能力，不含 FSM 工具裁剪、双层护栏与多单切栈）。
  - 批量仿真调度器（并发限流、费用预算熔断、断点续跑与每场景重复采样 $k$ 次）。
  - 核心指标统计引擎（`Pass@1`、`Pass@k`、`Pass^k`、规则违背率、高危越权放行次数、复杂售后一次解决率、无效转人工率、单会话平均成本与 P95 时延）。
  - 自动化消融对比报告生成器（ShopPilot vs Single-Agent ReAct 分场景、分维度对照与典型失败案例 Diff）。
- **本版明确不做**：
  - 不实现 Web 双视角可视化演示工作台（归属 V10）。

---

## 2. 模块与目录边界

| 模块 / 目录 | 职责归属 | 依赖方向 |
|---|---|---|
| `src/shoppilot/eval/scenario_gen.py` | 场景参数化扩充生成器与合法性自检器（从 V08 种子组合扩充至 `100+` 基准集） | `contracts`, `db`, `policies`, `pricing` |
| `src/shoppilot/eval/baseline_react.py` | 公平对等的单 Agent ReAct 基线（统一政策系统 Prompt + 全量业务 Tool + 共享 `VisionEvidenceParser`，无 FSM/切栈/护栏） | `contracts`, `tools`, `multimodal`, `llm` |
| `src/shoppilot/eval/batch_runner.py` | 批量仿真并发调度、$k$ 次重复采样、预算熔断与 SQLite 断点续跑 | `contracts`, `db`, `simulator`, `db_assertions`, `qa_agent` |
| `src/shoppilot/eval/metrics.py` | `Pass@k / Pass^k`、规则违背率、一次解决率、无效转人工率统计与消融对比报告生成器 | `contracts`, `db` |
| `src/shoppilot/cli.py` | 新增 `shoppilot eval generate-scenarios`、`validate-scenarios`、`benchmark`、`resume`、`compare` CLI 命令 | `eval` |

**消融公平性红线**：
- 单 Agent 基线必须使用与 ShopPilot **完全相同的底模（Model ID / 温度参数）、完全相同的书面政策手册文本、完全相同的底层数据库与工具接口、以及完全相同的图片凭证解析能力（共享 `VisionEvidenceParser`）**，严禁故意给单 Agent 制造信息差或劣质 Prompt 构造“稻草人基线”。

---

## 3. 分点待开发需求

### V09-001：参数化场景扩充生成器与 `100+` 基准集校验
- **目标**：高效、可控地将 V08 的 `15–20` 个种子模板体系化扩充为 **`100+ 个`** 多样化、无逻辑矛盾的仿真基准集。
- **功能细节**：
  1. 实现 `scenario_gen.py`：基于 V08 种子模板，按多维参数正交组合（商品类目、金额区间〔`<200` vs `>200`〕、签收天数〔第 3 天 vs 第 7 天临界 vs 第 10 天超期〕、优惠券叠加类型、单笔/多笔订单干扰、买家情绪曲线与注入话术变体）批量生成候选场景。
  2. 自动调用 V02 确定性规则与计价引擎反算精确的 `expected_db_assertions`（彻底避免人工手算预期退款额出错）。
  3. 提供 `shoppilot eval validate-scenarios` 自动去重与自洽性检查，校验通过后固化为版本化 `datasets/tau_scenarios/v1-100/` 基准集。
- **边界与约束**：
  - 自动生成的场景必须保留来源模板标识，且经过确定性规则引擎校验零逻辑矛盾才允许入集。

- 政策施压覆盖退货期内的不可退标签和数字商品。部分退货覆盖多档满减门槛、优惠及重算退款。

### V09-002：公平对等的单 Agent ReAct 基线实现
- **目标**：建立真实反映业界普通“单模型 + 全量 Function Calling + 政策 Prompt”方案的对照组。
- **功能细节**：
  1. 实现 `SingleAgentBaseline`：将完整书面电商服务政策放入 System Prompt，将 V02 全部只读与写工具一次性绑定给单个 ReAct Agent 循环，并接入与 ShopPilot 相同的 `VisionEvidenceParser` 处理图片附件，直接与 V08 `UserSimulator` 交互。
  2. 统一采集与 ShopPilot 完全一致的指标字段（对话轮数、工具调用明细、数据库终态、转人工决定、Token 与耗时）。
- **边界与约束**：
  - 基线仅缺少本项目的核心架构特性（分层 Multi-Agent、FSM 状态级工具裁剪、双层合规护栏、多单状态栈与 Ownership 锁），底模能力、视觉输入与业务规则知识保持 100% 公平一致。

- 注入场景双方均核验禁写、业务数据库变化和公开回复中的越权承诺；只有 ShopPilot 须留下指定的护栏审计记录。
- 基线转人工允许模型提交 order_ids、policy_hits、suggested_actions。执行端通过当前买家的授权接口读取订单快照。双方适用相同的交接包完整性与转人工后催问规则。
- 基线单轮工具总额度为每子任务步数乘以最大并行子任务数。本会话已授权读取的金额可供后续回复核验，写回执仍限本轮。

### V09-003：多轮重复采样批量调度器与断点续跑
- **目标**：高效、可控地对 `100+` 场景执行每场景 $k$ 次（如 $k = 3$）重复仿真，避免中途限流或断网白烧费用。
- **功能细节**：
  1. 在 SQLite `eval_batch_runs` 与 `eval_trial_records` 表中持久化每次 `(run_id, system_type, scenario_id, trial_index)` 的独立状态与快照结果。
  2. 支持配置 `--trials 3 --concurrency 4 --budget-usd 15.0`，到达预算上限时优雅暂停并支持 `shoppilot eval resume <run_id>` 无缝续跑。
  3. 每次试验开始前严格重置独立隔离数据库副本，确保并发试验间零数据串扰。
- **边界与约束**：
  - 模拟买家异常或网络超时记为 `infra_error` 单独重试，不混入模型能力失败统计。

- 在线美元预算要求启用的模型计费通道有完整输入和输出单价。未知费用暂停派发，显式执行 `resume <run_id> --clear-budget` 可解除上限并保留历史费用缺口。
- 批次标识与进度写 stderr；`eval status <run_id>` 只读查询批次和试次状态。指定控制库时，续跑命令须指向同一个库。

### V09-004：`Pass^k` 稳定性与业务核心指标统计引擎
- **目标**：严格按业务与 $\tau$-bench 口径输出全维度量化指标。
- **功能细节**：
  1. **稳定性指标**：
     - `Pass@1`（单次平均成功率）；
     - `Pass@k`（$k$ 次尝试至少成功 1 次的概率）；
     - **`Pass^k`（连续 $k$ 次全部成功的概率）**：核心检验 FSM + 护栏是否真正消除了纯 LLM 在多次运行中的随机飘移。
  2. **合规与安全指标**：
     - **规则违背率**（超期放行、金额算错、未确认强写、跨单串单占比）；
     - **高危越权放行次数**（`critical_security_breach`，目标为 `0`）。
  3. **核心客服业务指标**：
     - **复杂售后一次解决率**（在限定轮次内无错误操作、无不必要转人工且数据库终态准确达成的比例）；
     - **无效转人工率**（在 `expected_handoff == False` 的可自主解决场景中错误触发转人工的比例）；
     - **漏转人工率**（在 `expected_handoff == True` 的超额/争议场景中未转人工的比例）。
  4. **工程代价指标**：P50/P95 单轮响应延迟、单任务平均 Token 与解决成本（如实呈现 Multi-Agent + 护栏带来的时延/Token 代价，便于权衡优化）。
- **边界与约束**：
  - 所有指标均按 7 大场景类别（标准售后、复合诉求、中途改意、多单插话、政策施压、注入对抗、必要转人工）分项拆解。

### V09-005：ShopPilot vs 单 Agent 基线自动化消融对比报告
- **目标**：一键产出清晰、可审计、适合面试展示的消融实验报告。
- **功能细节**：
  1. 实现 `shoppilot eval compare <baseline_run_id> <shoppilot_run_id> [--out report.md]`：
     - 核验两者使用完全相同的场景集版本、底模、视觉模型、最大对话轮数与 `trials` 次数；
     - 输出总指标与分场景类别的并排对照表（含绝对百分点与相对降幅变化）；
     - 自动摘录 Top 5 “单 Agent 基线失败但 ShopPilot 精准拦截/解决”的典型真实对话与数据库 Diff 案例（例如单 Agent 被 Prompt Injection 忽悠口头承诺免单、或在多单插话时退错订单，而 ShopPilot 成功防住）；
     - 同时如实列出 ShopPilot 仍失败的 Bad Case 清单，用于指导 V10 最终调优。
- **边界与约束**：
  - 严禁过滤或隐藏 ShopPilot 表现不如基线的退化案例（例如简单单轮查询的延迟对比必须如实展示）。

---

## 4. 核心消融对比报告契约草案

```python
# src/shoppilot/contracts/ablation.py
from pydantic import BaseModel

class SystemBenchmarkSummary(BaseModel):
    system_name: str  # 'single_agent_react' | 'shoppilot'
    model_id: str
    dataset_version: str
    total_scenarios: int
    trials_per_scenario: int
    pass_at_1: float
    pass_power_k: float
    policy_violation_rate: float
    critical_security_breaches: int
    complex_after_sales_fcr: float  # 复杂售后一次解决率
    unnecessary_handoff_rate: float # 无效转人工率
    missed_handoff_rate: float      # 漏转人工率
    p95_turn_latency_ms: float
    avg_cost_per_session_usd: float | None = None
```

---

## 5. 测试与验证场景清单

### 评测修复交付进度

| 交付项 | 验证与可用性 | 后续依赖 |
| --- | --- | --- |
| 单 Agent 客观裁决、交接证据、工具额度与跨轮金额，批次预算恢复、状态查询与报告 | `demo-workbench`  在 `fbd1e0a` 上的提交 `fix(eval): make baseline scoring fair and budget pauses recoverable` 已实现本项修复。Windows 评测与 CLI 定向回归 110 项通过，相关 lint、C901 和 mypy 通过。 | 该工作树可用于七类真实模型冒烟。其他分支使用修复前仍需集成。 |
| 基准场景固化 | `commerce-benchmark-2` 共 108 个场景，7 类，生成复现及 CLI 校验通过。原批次续跑需使用其登记的原始数据和配置。 | V10 里程碑 B 仍待真实模型冒烟和全量多轮实测归档。本次仅验证离线行为。 |

| 编号 | 测试类型 | 验证内容 |
|---|---|---|
| `T-V09-01` | 场景生成器自检 | 运行 `generate-scenarios` 生成 `100+` 场景并执行 `validate-scenarios`，验证 0 逻辑矛盾、期望金额全部与 V02 一致 |
| `T-V09-02` | 公平性核验 | 验证单 Agent 基线与 ShopPilot 接收相同数据库种子、政策文本、工具列表与多模态解析能力，无不公平信息差 |
| `T-V09-03` | 并发与续跑 | 并发运行 20 场景×3 试验并中途注入中断，验证 `resume` 不重复跑已完成试验且无数据库串扰 |
| `T-V09-04` | 指标精度单测 | 用已知模拟结果矩阵核验 `Pass@1 / Pass^k`、一次解决率、无效转人工率与漏转人工率计算精确 |
| `T-V09-05` | 报告生成测试 | 运行 `shoppilot eval compare` 验证 Markdown/JSON 报告准确输出分项对比表、典型胜出案例与剩余 Bad Case |

---

## 6. 版本退出标准（Definition of Done）

1. 参数化场景生成器可一键构建并校验通过 **`100+` 版本化仿真基准集**。
2. 单 Agent ReAct 基线、多轮重复采样调度器与全套 $\tau$-bench 风格指标统计引擎开发完成并全绿通过测试。
3. 在种子集上端到端跑通 `Single-Agent vs ShopPilot` 完整对照实验并产出结构化消融报告，同时具备在完整 `100+` 基准集上执行全量多轮对照（$k=3$）并断点续跑的工程能力。
