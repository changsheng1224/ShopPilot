# ShopPilot V03 详细需求文档：LangGraph 单售后 FSM 与状态级工具裁剪

## 1. 版本定位与边界

- **版本号**：`V03`（产品基线 `v0.3.0`）
- **版本目标**：基于 **LangGraph** 落地第一条端到端可运行的**确定性有限状态机（FSM）售后 SOP 编排闭环**（覆盖退货退款、仅退款、换货与改地址），落地核心工程亮点——**按当前 FSM 节点状态物理裁剪可见工具集**（未完成身份核验、资格判定与买家显式确认前，模型根本看不到写工具），彻底杜绝纯自由循环跳步与状态漂移。
- **前置依赖**：`V01`（权威业务库与 FastAPI）、`V02`（规则引擎、精准计价与业务 Tool 目录）。
- **对应简历锚点**：`针对自由循环易跳步、状态漂移与越权风险，以有向状态图编排电商核心 SOP，并按当前节点状态动态过滤可见工具集（未完成身份与资格校验前屏蔽写接口）`。
- **本版范围**：
  - LangGraph 核心 `AgentState` 与售后 FSM 有向状态图定义（`INIT → IDENTIFY_ORDER → CHECK_ELIGIBILITY → AWAITING_USER_CONFIRM → EXECUTE_MUTATION → SETTLED / ESCALATED`）。
  - 状态级动态工具绑定器（按当前 `fsm_state` 严格白名单过滤 `bind_tools()` 可见集合）。
  - 确定性边转移守卫（Edge Guards：只凭数据库工具返回的真实回执推进状态，绝不凭模型口头声称推进）。
  - 可配置 LLM Provider 适配层（支持 DeepSeek / OpenAI 兼容端点及测试用 Fake LLM）。
  - 端到端交互式 CLI 对话入口（`shoppilot chat`）、基础 SQLite Checkpointer 会话持久化（供 V07 直接复用做 `interrupt/resume`）与 FastAPI `/chat` 接口。
- **本版明确不做**：
  - 不实现执行前/回复前独立双层合规护栏与防 Prompt Injection 校验（归属 V04）。
  - 不实现多专业 Agent（导购/订单/售后/争议）并行拆解（归属 V05）。
  - 不实现多订单切栈与人工坐席接管锁定（归属 V06–V07）。

---

## 2. 模块与目录边界

| 模块 / 目录 | 职责归属 | 依赖方向 |
|---|---|---|
| `src/shoppilot/llm/` | 统一 LLM Provider 工厂、流式回调与离线确定性 Fake LLM 测试桩 | `contracts` |
| `src/shoppilot/graphs/after_sales_fsm.py` | 售后 SOP 有向状态图、节点逻辑、Edge Guards、状态级工具白名单绑定器 | `contracts`, `tools`, `policies`, `llm` |
| `src/shoppilot/api/chat.py` & `cli.py` | `/chat` 会话接口与 `shoppilot chat` 终端交互消费者（实时打印当前 FSM 节点与允许工具集） | `graphs`, `services` |

**状态推进红线**：
- 状态机转移条件（Edge Guard）**只能读取结构化 Tool 执行事实**（如 `eligibility.decision == 'allow'`、`user_confirmed == True`、`mutation.ok == True`），模型生成的自由文本永远不能直接改写 `fsm_state`。

---

## 3. 分点待开发需求

### V03-001：LangGraph 售后 FSM 状态模型与节点流转图
- **目标**：用显式有向状态图固化电商售后标准作业程序（SOP），消灭模型跳步。
- **功能细节**：
  1. 定义 7 个核心 SOP 状态节点：
     - `INIT`（识别售后诉求：退货退款 / 仅退款 / 换货 / 改地址）
     - `IDENTIFY_ORDER`（定位具体订单与目标子项 SKU，缺少信息时主动澄清）
     - `CHECK_ELIGIBILITY`（调用规则引擎校验操作资格；现金退款额外取得绑定 `bound_item_id` 的单件 `RefundQuote`，换货核验目标规格、价格和库存）
     - `AWAITING_USER_CONFIRM`（向买家清晰展示精确退款额/换货规格/退货说明，等待买家明确同意；若买家拒绝则优雅退回或关闭）
     - `EXECUTE_MUTATION`（仅在确认后执行带幂等键的权威写工具）
     - `SETTLED`（向买家播报基于真实回执的受理单号与后续步骤）
     - `ESCALATED`（命中超额/争议/异常规则时收束至待转人工态，预留 V07 接管口）
  2. 支持按场景声明不同 SOP 子路径（如改地址走 `IDENTIFY_ORDER → CHECK_ELIGIBILITY → AWAITING_USER_CONFIRM → EXECUTE_MUTATION`，退货退款需额外核验 `RefundQuote`）。
- **边界与约束**：
  - 禁止从 `INIT / IDENTIFY_ORDER / CHECK_ELIGIBILITY` 直接跳转至 `EXECUTE_MUTATION`，图拓扑上物理不存在直连边。

### V03-002：状态级动态工具可见性白名单裁剪器
- **目标**：在模型推理前从物理上隔离不可用写接口，从源头降低工具误调与越权风险。
- **功能细节**：
  1. 维护显式映射表 `STATE_ALLOWED_TOOLS: dict[FsmState, list[str]]`：
     - `IDENTIFY_ORDER`：仅暴露只读查单/查物流工具（`list_user_orders`, `get_order_detail`, `get_shipment_tracking`）；
     - `CHECK_ELIGIBILITY`：仅暴露 `check_after_sales_eligibility`、`calculate_refund_quote`、`get_sku_stock_and_price`；
     - `AWAITING_USER_CONFIRM`：**暴露 0 个写工具**（仅允许向用户展示确认卡片并等待明确答复）；
     - `EXECUTE_MUTATION`：仅暴露与当前已确认意图匹配的单一个写工具（如仅暴露 `create_after_sales_request`，不同时暴露 `cancel_order` 或 `update_shipping_address`）。
  2. 每次调用 LLM 前，由工具裁剪器动态生成当前节点专属的工具 Schema 列表绑定给模型；即便模型在原始文本里伪造调用被屏蔽工具，执行层也会直接拒绝并记录 `TOOL_NOT_ALLOWED_IN_STATE`。
- **边界与约束**：
  - 写工具仅在 `EXECUTE_MUTATION` 节点单次授权可见，执行结算后立即退出该节点、回收写工具可见性。

### V03-003：确定性 Edge Guards 与防状态漂移校验
- **目标**：保证状态推进严格受真实业务事实驱动，防止多轮对话中参数悄悄漂移。
- **功能细节**：
  1. 进入 `EXECUTE_MUTATION` 前，要求资格为 `allow`、买家明确确认、执行参数与确认快照一致。现金退款还要核验同订单、同子项、同原因的有效 `quote_hash` 及已确认金额；换货核对已确认的 `target_sku_id` 和零现金金额，改地址核对已确认的新地址。
  2. 自动生成稳定 `idempotency_key = sha256(session_id + order_id + item_id + action_type + confirm_turn_id)`，防止网络抖动或节点重试导致重复建退款单。
- **边界与约束**：
  - 若用户在 `AWAITING_USER_CONFIRM` 阶段修改了诉求（例如从“仅退款”改口为“换货”），自动清空旧 `RefundQuote` 并回退至 `CHECK_ELIGIBILITY` 重算，杜绝拿旧报价执行新操作。

### V03-004：LLM Provider 适配与离线确定性测试桩
- **目标**：解耦模型厂商依赖，确保全部 FSM 状态流转测试可脱离真实模型离线秒级复现。
- **功能细节**：
  1. 封装 OpenAI-Compatible Chat Model 适配层（支持 DeepSeek、Qwen 等主流模型配置与超时/重试参数）。
  2. 实现脚本化 `ScriptedFakeChatModel`（可预设每轮模型回复与工具调用提案，包括恶意尝试在 `INIT` 阶段强调退款工具的异常提案），供自动化测试稳定验证状态机守卫。
- **边界与约束**：
  - 单轮对话配置最大图步数上限（`recursion_limit`），防止异常死循环。

### V03-005：基础 SQLite Checkpointer、交互式 CLI 与 `/chat` API
- **目标**：在 V03 落地 LangGraph 基础会话持久化并跑通完整端到端售后对话闭环，直观看到状态流转与工具裁剪。
- **功能细节**：
  1. 接入 LangGraph `SqliteSaver` Checkpointer，按 `session_id`（`thread_id`）持久化每轮状态快照，支持多轮续聊与进程重启恢复（后续 V07 人工接管 `interrupt/resume` 直接复用该 Checkpointer，不重复建设）。
  2. 提供 `shoppilot chat --user <user_id> [--scenario <seed.yaml>] [--debug-fsm]`：开启多轮终端对话，`--debug-fsm` 模式下每轮清晰打印当前 `fsm_state`、本节点允许工具集、工具执行回执与数据库变化。
  3. 提供 FastAPI `POST /api/chat` 接口，返回助手回复、当前状态节点与关联业务单号（SSE 流式推送推迟至 V10 统一实现）。
- **边界与约束**：
  - 每次会话启动时验证对应数据库用户存在。调用 V02 工具时从认证会话注入 `ToolContext.actor_user_id`，恢复会话后同样校验归属。异常断开不损坏已落盘 Checkpoint。

---

## 4. 核心状态机 State 契约草案

```python
# src/shoppilot/graphs/state.py
from typing import Literal, TypedDict

FsmState = Literal[
    'INIT', 'IDENTIFY_ORDER', 'CHECK_ELIGIBILITY',
    'AWAITING_USER_CONFIRM', 'EXECUTE_MUTATION', 'SETTLED', 'ESCALATED'
]

class AfterSalesState(TypedDict):
    session_id: str
    user_id: str
    fsm_state: FsmState
    intent: str | None
    bound_order_id: str | None
    bound_item_id: str | None
    eligibility_result: dict | None
    refund_quote: dict | None
    user_confirmed: bool
    mutation_receipt: dict | None
    messages: list
```

---

## 5. 测试与验证场景清单

| 编号 | 测试类型 | 验证内容 |
|---|---|---|
| `T-V03-01` | 工具裁剪单测 | 遍历 7 个节点，验证 `EXECUTE_MUTATION` 之外所有节点的绑定工具集中 100% 不含任何写工具 |
| `T-V03-02` | 防跳步对抗 | 用 Fake LLM 在 `INIT` 与 `IDENTIFY_ORDER` 强行提案调用 `create_after_sales_request`，验证被物理拦截并报 `TOOL_NOT_ALLOWED_IN_STATE` |
| `T-V03-03` | 中途改意回退 | 在 `AWAITING_USER_CONFIRM` 阶段用户改口“改为换货”，验证旧报价清空并正确回退至 `CHECK_ELIGIBILITY` |
| `T-V03-04` | 幂等执行单测 | 模拟 `EXECUTE_MUTATION` 节点重试，验证同一确认轮次生成相同 `idempotency_key`、数据库仅落 1 条售后单 |
| `T-V03-05` | 端到端闭环 | 跑通退货退款、超期拒退、超 200 元转 `ESCALATED` 三条完整多轮对话，核对最终数据库状态 100% 吻合 |

---

## 6. 版本退出标准（Definition of Done）

1. `shoppilot chat` 与 `/api/chat` 端到端跑通退货退款、仅退款、换货、改地址四类售后主链路。
2. 状态级工具白名单裁剪、确定性 Edge Guard 与防中途改意漂移全部通过自动化测试验证。
3. 任意异常或模型尝试跳步均无法绕过资格校验与买家确认直接触发数据库写入。

## 7. 分支验收记录（2026-12-01）

| 验收项 | 验证结果 |
|---|---|
| T-V03-01、02 工具可见性与拒绝 | 七个节点逐一核对可见 Schema。INIT 和 IDENTIFY_ORDER 的越界提案返回 `TOOL_NOT_ALLOWED_IN_STATE`，业务库和幂等回执均无变化。 |
| T-V03-03 改意 | 买家把退货退款改为换货后重新核验资格。重建应用后，另一用户确认得到 404，原买家确认后只生成零现金的换货申请。 |
| T-V03-04 同轮重试 | 模拟写业务库成功、持久化图回执前中断，重启后按原确认轮次和幂等键重放，只有一条售后记录。 |
| T-V03-05 端到端 | HTTP 和 CLI 均验证退货退款、未发货仅退款、同价换货和改地址。未发货整行仅退款的商品 10000 分与原运费 600 分分别匹配权威报价。签收超窗 1 分钟拒退；同单已退 10000 分后再申请 10001 分转人工，两条路径均无新增业务或幂等记录。 |

受理单状态为 `APPLIED`，数据库差异可区分申请受理与退款到账。离线安装 wheel 后已验证 `/openapi.json` 版本为 `0.3.0`，两个 CLI 入口均可运行。真实厂商端点未执行。命令、用例数及运行环境见 [阶段 6 验证记录](./V03-L2-原子任务拆解清单.md)。
