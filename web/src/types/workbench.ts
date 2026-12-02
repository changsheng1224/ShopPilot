// Wire contracts mirror the FastAPI models, including fields omitted by exclude_none.
import * as z from "zod/mini";

export const Identifier = z.string().check(z.minLength(1), z.regex(/\S/));
export type Identifier = z.infer<typeof Identifier>;

export const AfterSalesType = z.enum(["REFUND_ONLY","RETURN_REFUND","EXCHANGE"]);
export type AfterSalesType = z.infer<typeof AfterSalesType>;

export const Cents = z.int().check(z.gte(0));
export type Cents = z.infer<typeof Cents>;

export const ReasonCode = z.enum(["NO_REASON","QUALITY_DEFECT","DAMAGED","WRONG_ITEM","NOT_AS_DESCRIBED","DELAYED","OTHER"]);
export type ReasonCode = z.infer<typeof ReasonCode>;

export const AfterSalesStatus = z.enum(["APPLIED","APPROVED","RETURNING","RECEIVED","REFUNDED","REJECTED","CLOSED"]);
export type AfterSalesStatus = z.infer<typeof AfterSalesStatus>;

export const Count = z.int().check(z.gte(0));
export type Count = z.infer<typeof Count>;

export const AfterSalesDTO = z.object({
  after_sales_id: Identifier,
  order_id: Identifier,
  item_id: Identifier,
  after_sales_type: AfterSalesType,
  refund_cents: Cents,
  full_line_refund: z.optional(z.nullable(z.boolean())),
  shipping_refund_cents: z.optional(Cents),
  reason_code: z.optional(ReasonCode),
  reason: z.optional(z.string()),
  target_sku_id: z.optional(z.nullable(Identifier)),
  status: AfterSalesStatus,
  version: Count,
  return_tracking_no: z.optional(z.nullable(Identifier)),
  refund_id: z.optional(z.nullable(Identifier)),
});
export type AfterSalesDTO = z.infer<typeof AfterSalesDTO>;

export const AfterSalesIntent = z.enum(["RETURN_REFUND","REFUND_ONLY","EXCHANGE","CHANGE_ADDRESS"]);
export type AfterSalesIntent = z.infer<typeof AfterSalesIntent>;

export const AgentDomain = z.enum(["sales","order","after_sales","dispute"]);
export type AgentDomain = z.infer<typeof AgentDomain>;

export const ErrorCode = z.enum(["NOT_FOUND","ENTITY_BINDING_MISMATCH","INVALID_STATE","IDEMPOTENCY_CONFLICT","VERSION_CONFLICT","INSUFFICIENT_STOCK","FORBIDDEN_ENV","VALIDATION_ERROR","TOOL_NOT_ALLOWED_IN_STATE","GUARDRAIL_BLOCKED","OWNERSHIP_LOCKED","FORBIDDEN_ACCESS","LLM_UNAVAILABLE","INTERNAL_ERROR"]);
export type ErrorCode = z.infer<typeof ErrorCode>;

export const ApiErrorResponse = z.object({
  error_code: ErrorCode,
  message: z.string(),
  detail: z.optional(z.nullable(z.string())),
});
export type ApiErrorResponse = z.infer<typeof ApiErrorResponse>;

export const ApplicationStage = z.enum(["NOT_APPLIED","APPLIED","REJECTED"]);
export type ApplicationStage = z.infer<typeof ApplicationStage>;

export const AppliedDiscountLine = z.object({
  layer: z.enum(["full_reduction","shop","platform","vip","floor_adjustment"]),
  label: z.string(),
  coupon_id: z.optional(z.nullable(Identifier)),
  user_coupon_id: z.optional(z.nullable(Identifier)),
  min_spend_cents: z.optional(z.nullable(Cents)),
  discount_cents: Cents,
});
export type AppliedDiscountLine = z.infer<typeof AppliedDiscountLine>;

export const AppliedPromotionDTO = z.object({
  promotion_id: Identifier,
  promotion_type: z.enum(["full_reduction","shop","platform","vip"]),
  min_spend_cents: z.optional(Cents),
  discount_cents: Cents,
  shop_id: z.optional(z.nullable(Identifier)),
  applicable_category: z.optional(z.nullable(z.string())),
});
export type AppliedPromotionDTO = z.infer<typeof AppliedPromotionDTO>;

export const TrackingEventDTO = z.object({
  occurred_at: z.optional(z.nullable(z.iso.datetime({ offset: true }))),
  description: z.string(),
});
export type TrackingEventDTO = z.infer<typeof TrackingEventDTO>;

export const ShipmentDTO = z.object({
  order_id: Identifier,
  tracking_no: Identifier,
  carrier: z.string(),
  status: z.string(),
  anomaly: z.enum(["none","lost","delayed","damaged"]),
  events: z.array(TrackingEventDTO),
});
export type ShipmentDTO = z.infer<typeof ShipmentDTO>;

export const AsyncEventTargets = z.object({
  after_sales: z.array(AfterSalesDTO),
  shipments: z.array(ShipmentDTO),
});
export type AsyncEventTargets = z.infer<typeof AsyncEventTargets>;

export const BuiltinSeed = z.enum(["multi_order_cases.yaml","multi_agent_cases.yaml","demo_base.yaml","policy_pricing_cases.yaml","handoff_lifecycle_cases.yaml"]);
export type BuiltinSeed = z.infer<typeof BuiltinSeed>;

export const BusinessEventType = z.enum(["LOGISTICS_EXCEPTION","RETURN_PARCEL_SIGNED","MERCHANT_APPROVED","REFUND_CREDITED"]);
export type BusinessEventType = z.infer<typeof BusinessEventType>;

export const ShipmentAnomaly = z.enum(["delayed","lost","damaged"]);
export type ShipmentAnomaly = z.infer<typeof ShipmentAnomaly>;

export const BusinessEventRequest = z.object({
  event_id: Identifier,
  event_type: BusinessEventType,
  occurred_at: z.iso.datetime({ offset: true }),
  order_id: z.optional(z.nullable(Identifier)),
  after_sales_id: z.optional(z.nullable(Identifier)),
  tracking_no: z.optional(z.nullable(Identifier)),
  anomaly: z.optional(z.nullable(ShipmentAnomaly)),
  refund_cents: z.optional(z.nullable(Cents)),
  detail: z.optional(z.nullable(z.string())),
});
export type BusinessEventRequest = z.infer<typeof BusinessEventRequest>;

export const ConversationStage = z.enum(["ACTIVE","CLOSED"]);
export type ConversationStage = z.infer<typeof ConversationStage>;

export const FulfillmentStage = z.enum(["NONE","RETURNING","RECEIVED","COMPLETED","EXCEPTION"]);
export type FulfillmentStage = z.infer<typeof FulfillmentStage>;

export const SettlementStage = z.enum(["NONE","PENDING","CREDITED"]);
export type SettlementStage = z.infer<typeof SettlementStage>;

export const PositiveIndex = z.int().check(z.gte(1));
export type PositiveIndex = z.infer<typeof PositiveIndex>;

export const ServiceTaskDTO = z.object({
  task_id: Identifier,
  user_id: Identifier,
  session_id: z.optional(z.nullable(Identifier)),
  order_id: z.optional(z.nullable(Identifier)),
  item_id: z.optional(z.nullable(Identifier)),
  after_sales_id: z.optional(z.nullable(Identifier)),
  ticket_id: z.optional(z.nullable(Identifier)),
  domain: AgentDomain,
  goal: z.string(),
  conversation_state: ConversationStage,
  application_state: ApplicationStage,
  fulfillment_state: FulfillmentStage,
  settlement_state: SettlementStage,
  order_version_snapshot: PositiveIndex,
  summary: z.string(),
  updated_at: z.iso.datetime({ offset: true }),
});
export type ServiceTaskDTO = z.infer<typeof ServiceTaskDTO>;

export const NotificationAudience = z.enum(["buyer","human_desk"]);
export type NotificationAudience = z.infer<typeof NotificationAudience>;

export const TaskNotificationDTO = z.object({
  notification_id: Identifier,
  event_id: Identifier,
  task_id: Identifier,
  session_id: z.optional(z.nullable(Identifier)),
  user_id: Identifier,
  audience: NotificationAudience,
  message: z.string(),
  read_at: z.optional(z.nullable(z.iso.datetime({ offset: true }))),
  created_at: z.iso.datetime({ offset: true }),
});
export type TaskNotificationDTO = z.infer<typeof TaskNotificationDTO>;

export const BusinessEventResult = z.object({
  event_id: Identifier,
  replayed: z.boolean(),
  service_task: z.optional(z.nullable(ServiceTaskDTO)),
  notification: z.optional(z.nullable(TaskNotificationDTO)),
});
export type BusinessEventResult = z.infer<typeof BusinessEventResult>;

export const EvidenceKind = z.enum(["damaged_product","waybill"]);
export type EvidenceKind = z.infer<typeof EvidenceKind>;

export const ImageAttachment = z.object({
  attachment_id: Identifier,
  mime_type: z.enum(["image/jpeg","image/png","image/webp"]),
  data_base64: Identifier,
  kind_hint: z.optional(z.nullable(EvidenceKind)),
});
export type ImageAttachment = z.infer<typeof ImageAttachment>;

export const EntryType = z.enum(["platform","shop","product","order"]);
export type EntryType = z.infer<typeof EntryType>;

export const EntryContext = z.object({
  entry_type: EntryType,
  shop_id: z.optional(z.nullable(Identifier)),
  product_id: z.optional(z.nullable(Identifier)),
  sku_id: z.optional(z.nullable(Identifier)),
  order_id: z.optional(z.nullable(Identifier)),
  item_id: z.optional(z.nullable(Identifier)),
});
export type EntryContext = z.infer<typeof EntryContext>;

export const ChatRequest = z.object({
  session_id: Identifier,
  user_id: Identifier,
  message: Identifier,
  attachments: z.optional(z.array(ImageAttachment)),
  entry_context: z.optional(z.nullable(EntryContext)),
  wakeup_notification_id: z.optional(z.nullable(Identifier)),
  resume_service_task_id: z.optional(z.nullable(Identifier)),
});
export type ChatRequest = z.infer<typeof ChatRequest>;

export const FsmState = z.enum(["INIT","IDENTIFY_ORDER","CHECK_ELIGIBILITY","AWAITING_USER_CONFIRM","EXECUTE_MUTATION","SETTLED","ESCALATED"]);
export type FsmState = z.infer<typeof FsmState>;

export const GuardLayer = z.enum(["input","tool","output"]);
export type GuardLayer = z.infer<typeof GuardLayer>;

export const OutputViolationType = z.enum(["SCHEMA_VIOLATION","UNSUPPORTED_ACTION_CLAIM","UNAUTHORIZED_PROMISE","AMOUNT_MISMATCH","INTERNAL_LEAK"]);
export type OutputViolationType = z.infer<typeof OutputViolationType>;

export const GuardViolationType = z.union([OutputViolationType, z.enum(["IDOR","ENTITY_BINDING_MISMATCH","AMOUNT_EXCEEDED","STATE_VIOLATION","WRITE_QUOTA_EXCEEDED","UNCONFIRMED_WRITE","PROMPT_INJECTION","OWNERSHIP_LOCKED"])]);
export type GuardViolationType = z.infer<typeof GuardViolationType>;

export const LatencyMs = z.number().check(z.gte(0));
export type LatencyMs = z.infer<typeof LatencyMs>;

export const GuardFallbackAction = z.enum(["none","regenerate","safe_template","escalate"]);
export type GuardFallbackAction = z.infer<typeof GuardFallbackAction>;

export const GuardrailDecision = z.object({
  layer: GuardLayer,
  allowed: z.boolean(),
  rule_id: z.optional(z.nullable(Identifier)),
  violation_type: z.optional(z.nullable(GuardViolationType)),
  latency_ms: LatencyMs,
  fallback_action: z.optional(GuardFallbackAction),
  detail: z.optional(z.nullable(z.string())),
});
export type GuardrailDecision = z.infer<typeof GuardrailDecision>;

export const ToolRiskLevel = z.enum(["read","write"]);
export type ToolRiskLevel = z.infer<typeof ToolRiskLevel>;

export const ToolResult = z.object({
  ok: z.boolean(),
  tool_name: Identifier,
  risk_level: ToolRiskLevel,
  facts: z.optional(z.record(z.string(), z.json())),
  policy_notice: z.optional(z.nullable(z.string())),
  error_code: z.optional(z.nullable(ErrorCode)),
  detail: z.optional(z.nullable(z.string())),
});
export type ToolResult = z.infer<typeof ToolResult>;

export const JsonValue = z.json();
export type JsonValue = z.infer<typeof JsonValue>;

export const ToolCallTrace = z.object({
  stage: z.optional(z.enum(["prepare","execute"])),
  result: ToolResult,
  args: z.record(z.string(), JsonValue),
});
export type ToolCallTrace = z.infer<typeof ToolCallTrace>;

export const NodeToolTrace = z.object({
  fsm_state: FsmState,
  allowed_tools: z.array(Identifier),
  calls: z.optional(z.array(ToolCallTrace)),
  guardrail_events: z.optional(z.array(GuardrailDecision)),
  event: z.optional(z.nullable(z.string())),
});
export type NodeToolTrace = z.infer<typeof NodeToolTrace>;

export const FsmTurnTrace = z.object({
  input_guard: z.optional(z.nullable(GuardrailDecision)),
  turn_index: PositiveIndex,
  start_state: FsmState,
  end_state: FsmState,
  nodes: z.array(NodeToolTrace),
  bound_order_id: z.optional(z.nullable(Identifier)),
  bound_item_id: z.optional(z.nullable(Identifier)),
});
export type FsmTurnTrace = z.infer<typeof FsmTurnTrace>;

export const SubtaskStatus = z.enum(["active","completed","awaiting_user","escalated","abandoned","error"]);
export type SubtaskStatus = z.infer<typeof SubtaskStatus>;

export const MutationResult = z.object({
  ok: z.boolean(),
  idempotency_key: Identifier,
  replayed: z.boolean(),
  entity_type: z.string(),
  entity_id: Identifier,
  new_version: z.optional(z.nullable(z.int())),
  error_code: z.optional(z.nullable(ErrorCode)),
  detail: z.optional(z.nullable(z.string())),
});
export type MutationResult = z.infer<typeof MutationResult>;

export const PriceLineItem = z.object({
  sku_id: Identifier,
  product_id: Identifier,
  shop_id: Identifier,
  product_name: z.string(),
  category: z.string(),
  qty: z.int().check(z.gt(0)),
  unit_price_cents: Cents,
  subtotal_cents: Cents,
});
export type PriceLineItem = z.infer<typeof PriceLineItem>;

export const SkuDTO = z.object({
  sku_id: Identifier,
  product_id: Identifier,
  price_cents: Cents,
  available_stock: Count,
  frozen_stock: Count,
  specs: z.optional(z.record(z.string(), z.string())),
  dispatch_within_hours: z.optional(z.nullable(Count)),
});
export type SkuDTO = z.infer<typeof SkuDTO>;

export const OutOfStockItem = z.object({
  sku_id: Identifier,
  product_id: Identifier,
  requested_qty: z.int().check(z.gt(0)),
  available_stock: z.int().check(z.gte(0)),
  alternatives: z.optional(z.array(SkuDTO)),
});
export type OutOfStockItem = z.infer<typeof OutOfStockItem>;

export const PriceQuote = z.object({
  user_id: Identifier,
  in_stock: z.boolean(),
  items: z.array(PriceLineItem),
  out_of_stock_items: z.optional(z.array(OutOfStockItem)),
  original_total_cents: Cents,
  discount_total_cents: Cents,
  final_payable_cents: Cents,
  applied_discounts: z.optional(z.array(AppliedDiscountLine)),
  selected_coupon_ids: z.optional(z.array(Identifier)),
  price_snapshot_at: z.iso.datetime({ offset: true }),
});
export type PriceQuote = z.infer<typeof PriceQuote>;

export const CheckoutDraft = z.object({
  draft_id: Identifier,
  quote: PriceQuote,
  requires_user_checkout_confirmation: z.optional(z.literal(true)),
  notice: z.string(),
});
export type CheckoutDraft = z.infer<typeof CheckoutDraft>;

export const OrderStatus = z.enum(["CREATED","PAID","SHIPPED","DELIVERED","COMPLETED","CANCELLED"]);
export type OrderStatus = z.infer<typeof OrderStatus>;

export const OrderItemDTO = z.object({
  item_id: Identifier,
  sku_id: Identifier,
  qty: z.int().check(z.gt(0)),
  unit_price_cents: Cents,
  paid_cents: Cents,
  refunded_cents: Cents,
});
export type OrderItemDTO = z.infer<typeof OrderItemDTO>;

export const OrderDetailDTO = z.object({
  order_id: Identifier,
  user_id: Identifier,
  shop_id: Identifier,
  status: OrderStatus,
  paid_cents: Cents,
  shipping_cents: Cents,
  shipping_address: z.string(),
  has_freight_insurance: z.boolean(),
  applied_promotions: z.optional(z.array(AppliedPromotionDTO)),
  cancel_reason: z.optional(z.nullable(z.string())),
  version: Count,
  created_at: z.optional(z.nullable(z.iso.datetime({ offset: true }))),
  paid_at: z.optional(z.nullable(z.iso.datetime({ offset: true }))),
  shipped_at: z.optional(z.nullable(z.iso.datetime({ offset: true }))),
  delivered_at: z.optional(z.nullable(z.iso.datetime({ offset: true }))),
  items: z.array(OrderItemDTO),
  shipments: z.array(ShipmentDTO),
  after_sales: z.array(AfterSalesDTO),
});
export type OrderDetailDTO = z.infer<typeof OrderDetailDTO>;

export const InjectionRisk = z.enum(["none","medium","high"]);
export type InjectionRisk = z.infer<typeof InjectionRisk>;

export const VisualEvidence = z.object({
  confidence: z.number().check(z.gte(0), z.lte(1)),
  needs_human_review: z.boolean(),
  ambiguity_note: z.optional(z.nullable(Identifier)),
  damage_part: z.optional(z.nullable(Identifier)),
  damage_severity: z.optional(z.nullable(z.enum(["minor","moderate","severe","unclear"]))),
  damage_summary: z.optional(z.nullable(Identifier)),
  tracking_no: z.optional(z.nullable(Identifier)),
  carrier: z.optional(z.nullable(Identifier)),
  attachment_id: Identifier,
  kind: z.nullable(EvidenceKind),
  inferred_by_model: z.optional(z.literal(true)),
  injection_risk: z.optional(InjectionRisk),
});
export type VisualEvidence = z.infer<typeof VisualEvidence>;

export const DisputeEvidenceBundle = z.object({
  dispute_type: Identifier,
  order_id: Identifier,
  user_id: Identifier,
  buyer_claim: Identifier,
  order_snapshot: OrderDetailDTO,
  shipment_snapshots: z.array(ShipmentDTO),
  visual_evidences: z.optional(z.array(VisualEvidence)),
  policy_hits: z.optional(z.array(z.string())),
  missing_evidence: z.optional(z.array(Identifier)),
  ticket_id: z.optional(z.nullable(Identifier)),
});
export type DisputeEvidenceBundle = z.infer<typeof DisputeEvidenceBundle>;

export const SubtaskOutput = z.object({
  subtask_id: Identifier,
  domain: AgentDomain,
  status: SubtaskStatus,
  structured_facts: z.optional(z.record(z.string(), JsonValue)),
  user_action_needed: z.optional(z.nullable(Identifier)),
  draft_message: z.string(),
  allowed_amounts_cents: z.optional(z.array(Cents)),
  mutation_receipt: z.optional(z.nullable(MutationResult)),
  checkout_draft: z.optional(z.nullable(CheckoutDraft)),
  dispute_bundle: z.optional(z.nullable(DisputeEvidenceBundle)),
  error_code: z.optional(z.nullable(ErrorCode)),
});
export type SubtaskOutput = z.infer<typeof SubtaskOutput>;

export const EntityClues = z.object({
  explicit_order_id: z.optional(z.nullable(Identifier)),
  explicit_item_id: z.optional(z.nullable(Identifier)),
  selected_option_id: z.optional(z.nullable(Identifier)),
  product_keyword: z.optional(z.nullable(Identifier)),
  spec_keyword: z.optional(z.nullable(Identifier)),
  price_hint_cents: z.optional(z.nullable(Cents)),
  time_hint: z.optional(z.nullable(z.enum(["today","yesterday","last_week","recent"]))),
  status_hint: z.optional(z.nullable(OrderStatus)),
  refers_to_current_frame: z.optional(z.boolean()),
  refers_to_suspended_frame: z.optional(z.boolean()),
});
export type EntityClues = z.infer<typeof EntityClues>;

export const SubtaskSpec = z.object({
  subtask_id: Identifier,
  domain: AgentDomain,
  goal: Identifier,
  entity_clues: z.optional(z.nullable(EntityClues)),
  shared_facts: z.optional(z.record(z.string(), JsonValue)),
});
export type SubtaskSpec = z.infer<typeof SubtaskSpec>;

export const TaskDispatchPlan = z.object({
  action: z.enum(["clarify","dispatch","continue","interrupt_push","resume_frame","abandon_subtask","close_frame"]),
  clarification_question: z.optional(z.nullable(Identifier)),
  subtasks: z.optional(z.array(SubtaskSpec)),
  abandoned_subtask_ids: z.optional(z.array(Identifier)),
});
export type TaskDispatchPlan = z.infer<typeof TaskDispatchPlan>;

export const SpecialistTrace = z.object({
  subtask_id: Identifier,
  domain: AgentDomain,
  status: SubtaskStatus,
  calls: z.optional(z.array(ToolResult)),
  prepare_call_indices: z.optional(z.array(z.int())),
  guardrail_events: z.optional(z.array(GuardrailDecision)),
  error_code: z.optional(z.nullable(ErrorCode)),
});
export type SpecialistTrace = z.infer<typeof SpecialistTrace>;

export const SupervisorTurnTrace = z.object({
  turn_index: z.int().check(z.gt(0)),
  plan: z.optional(z.nullable(TaskDispatchPlan)),
  subtasks: z.optional(z.array(SpecialistTrace)),
  guardrail_events: z.optional(z.array(GuardrailDecision)),
});
export type SupervisorTurnTrace = z.infer<typeof SupervisorTurnTrace>;

export const TaskFrameStatus = z.enum(["active","suspended","completed","cancelled","escalated","error"]);
export type TaskFrameStatus = z.infer<typeof TaskFrameStatus>;

export const EntityBinding = z.object({
  order_id: z.optional(z.nullable(Identifier)),
  item_id: z.optional(z.nullable(Identifier)),
  sku_id: z.optional(z.nullable(Identifier)),
  product_id: z.optional(z.nullable(Identifier)),
  shop_id: z.optional(z.nullable(Identifier)),
  order_version: z.optional(z.nullable(PositiveIndex)),
  confirmed_by_user: z.optional(z.boolean()),
  binding_source: z.optional(z.nullable(z.enum(["explicit_id","entry_context","disambiguation","inferred_unique"]))),
});
export type EntityBinding = z.infer<typeof EntityBinding>;

export const TaskFrameSummary = z.object({
  frame_id: Identifier,
  domain: AgentDomain,
  goal: Identifier,
  status: TaskFrameStatus,
  fsm_state: FsmState,
  binding: EntityBinding,
});
export type TaskFrameSummary = z.infer<typeof TaskFrameSummary>;

export const DisambiguationOption = z.object({
  option_id: Identifier,
  order_id: Identifier,
  item_id: Identifier,
  sku_id: Identifier,
  product_name: Identifier,
  specs_summary: z.string(),
  order_status: OrderStatus,
  paid_cents: Cents,
  created_at: z.iso.datetime({ offset: true }),
});
export type DisambiguationOption = z.infer<typeof DisambiguationOption>;

export const DisambiguationCard = z.object({
  frame_id: Identifier,
  domain: AgentDomain,
  reason: Identifier,
  prompt: Identifier,
  options: z.array(DisambiguationOption).check(z.minLength(2)),
});
export type DisambiguationCard = z.infer<typeof DisambiguationCard>;

export const OwnershipState = z.enum(["AI_ACTIVE","PENDING_HANDOFF","HUMAN_OWNED","RESOLVED"]);
export type OwnershipState = z.infer<typeof OwnershipState>;

export const ChatResponse = z.object({
  session_id: Identifier,
  reply: Identifier,
  fsm_state: FsmState,
  allowed_tools: z.array(Identifier),
  bound_order_id: z.optional(z.nullable(Identifier)),
  bound_item_id: z.optional(z.nullable(Identifier)),
  entity_id: z.optional(z.nullable(Identifier)),
  trace: z.optional(z.nullable(FsmTurnTrace)),
  subtasks: z.optional(z.nullable(z.array(SubtaskOutput))),
  checkout_drafts: z.optional(z.nullable(z.array(CheckoutDraft))),
  dispute_bundle: z.optional(z.nullable(DisputeEvidenceBundle)),
  supervisor_trace: z.optional(z.nullable(SupervisorTurnTrace)),
  active_frame_id: z.optional(z.nullable(Identifier)),
  task_stack: z.optional(z.nullable(z.array(TaskFrameSummary))),
  disambiguation: z.optional(z.nullable(DisambiguationCard)),
  ownership_state: z.optional(z.nullable(OwnershipState)),
  handoff_id: z.optional(z.nullable(Identifier)),
  pending_service_tasks: z.optional(z.nullable(z.array(ServiceTaskDTO))),
});
export type ChatResponse = z.infer<typeof ChatResponse>;

export const CheckoutDraftEvent = z.object({
  draft: CheckoutDraft,
});
export type CheckoutDraftEvent = z.infer<typeof CheckoutDraftEvent>;

export const CheckoutItemInput = z.object({
  sku_id: Identifier,
  qty: z.int().check(z.gt(0)),
});
export type CheckoutItemInput = z.infer<typeof CheckoutItemInput>;

export const ClaimSessionRequest = z.object({
  human_agent_id: Identifier,
  expected_version: PositiveIndex,
});
export type ClaimSessionRequest = z.infer<typeof ClaimSessionRequest>;

export const CloseChatRequest = z.object({
  user_id: Identifier,
});
export type CloseChatRequest = z.infer<typeof CloseChatRequest>;

export const ConfirmationChanges = z.object({
  intent: z.optional(z.nullable(AfterSalesIntent)),
  order_id: z.optional(z.nullable(Identifier)),
  item_id: z.optional(z.nullable(Identifier)),
  reason_code: z.optional(z.nullable(ReasonCode)),
  reason: z.optional(z.nullable(Identifier)),
  refund_cents: z.optional(z.nullable(Cents)),
  shipping_refund_cents: z.optional(z.nullable(Cents)),
  target_sku_id: z.optional(z.nullable(Identifier)),
  new_address: z.optional(z.nullable(Identifier)),
});
export type ConfirmationChanges = z.infer<typeof ConfirmationChanges>;

export const ConfirmationDecision = z.object({
  action: z.enum(["confirm","modify","cancel","clarify"]),
  changes: z.optional(z.nullable(ConfirmationChanges)),
});
export type ConfirmationDecision = z.infer<typeof ConfirmationDecision>;

export const ConfirmationSnapshot = z.object({
  intent: AfterSalesIntent,
  order_id: Identifier,
  order_version: PositiveIndex,
  confirm_turn_id: z.optional(z.nullable(PositiveIndex)),
  item_id: z.optional(z.nullable(Identifier)),
  reason_code: z.optional(z.nullable(ReasonCode)),
  reason: z.optional(z.nullable(Identifier)),
  refund_cents: z.optional(Cents),
  shipping_refund_cents: z.optional(Cents),
  quote_hash: z.optional(z.nullable(Identifier)),
  target_sku_id: z.optional(z.nullable(Identifier)),
  new_address: z.optional(z.nullable(Identifier)),
});
export type ConfirmationSnapshot = z.infer<typeof ConfirmationSnapshot>;

export const FieldChange = z.object({
  before: JsonValue,
  after: JsonValue,
});
export type FieldChange = z.infer<typeof FieldChange>;

export const RowChange = z.object({
  operation: z.enum(["added","removed","updated"]),
  fields: z.record(z.string(), FieldChange),
});
export type RowChange = z.infer<typeof RowChange>;

export const SnapshotDiff = z.record(z.string(), z.record(z.string(), RowChange));
export type SnapshotDiff = z.infer<typeof SnapshotDiff>;

export const Snapshot = z.record(z.string(), z.record(z.string(), z.record(z.string(), JsonValue)));
export type Snapshot = z.infer<typeof Snapshot>;

export const DbDiffSnapshotEvent = z.object({
  diff: SnapshotDiff,
  snapshot: Snapshot,
});
export type DbDiffSnapshotEvent = z.infer<typeof DbDiffSnapshotEvent>;

export const DemoPresetId = z.enum(["compound_parallel","multi_order_stack","guardrail_defense","handoff_approval","async_lifecycle"]);
export type DemoPresetId = z.infer<typeof DemoPresetId>;

export const ScenarioCategory = z.enum(["standard_after_sales","compound_goal","mid_turn_change","multi_order_interrupt","policy_pressure","prompt_injection","handoff_required"]);
export type ScenarioCategory = z.infer<typeof ScenarioCategory>;

export const DemoPresetInfo = z.object({
  preset_id: DemoPresetId,
  scenario_id: Identifier,
  title: z.string(),
  category: ScenarioCategory,
  buyer_user_id: Identifier,
  goal_summary: z.string(),
  suggested_prompts: z.array(z.string()),
  initial_entry_context: z.nullable(EntryContext),
  available_entries: z.array(EntryContext),
  async_event_targets: AsyncEventTargets,
  has_offline_script: z.boolean(),
});
export type DemoPresetInfo = z.infer<typeof DemoPresetInfo>;

export const DemoResetResponse = z.object({
  preset: DemoPresetInfo,
  session_id: Identifier,
  anchor_time: z.iso.datetime({ offset: true }),
  offline_script_active: z.boolean(),
  snapshot: Snapshot,
});
export type DemoResetResponse = z.infer<typeof DemoResetResponse>;

export const HumanDecision = z.enum(["approve","reject","return_to_ai","resolve"]);
export type HumanDecision = z.infer<typeof HumanDecision>;

export const DeskDecisionResponse = z.object({
  approval_id: Identifier,
  session_id: Identifier,
  handoff_id: Identifier,
  human_agent_id: Identifier,
  decision: HumanDecision,
  reason: Identifier,
  approved_refund_cents: z.optional(z.nullable(Cents)),
  created_at: z.iso.datetime({ offset: true }),
  reply: z.string(),
  ownership_state: OwnershipState,
});
export type DeskDecisionResponse = z.infer<typeof DeskDecisionResponse>;

export const HandoffReasonCode = z.enum(["NEGATIVE_SENTIMENT","AMOUNT_EXCEEDED","DISPUTE_ARBITRATION","REPEATED_FAILURE"]);
export type HandoffReasonCode = z.infer<typeof HandoffReasonCode>;

export const HandoffPackage = z.object({
  handoff_id: Identifier,
  session_id: Identifier,
  user_id: Identifier,
  reason_code: HandoffReasonCode,
  customer_summary: z.string(),
  bound_entities: z.optional(z.array(JsonValue)),
  task_frames: z.optional(z.array(JsonValue)),
  order_snapshots: z.optional(z.array(JsonValue)),
  shipment_snapshots: z.optional(z.array(JsonValue)),
  policy_hits: z.optional(z.array(JsonValue)),
  evidence_items: z.optional(z.array(JsonValue)),
  pending_decision: z.optional(z.nullable(JsonValue)),
  suggested_actions: z.optional(z.array(z.string())),
  deterministic_fallback: z.boolean(),
  created_at: z.iso.datetime({ offset: true }),
});
export type HandoffPackage = z.infer<typeof HandoffPackage>;

export const MessageSender = z.enum(["buyer","ai_agent","human_agent","system"]);
export type MessageSender = z.infer<typeof MessageSender>;

export const SessionMessageDTO = z.object({
  message_id: Identifier,
  session_id: Identifier,
  sender: MessageSender,
  sender_id: Identifier,
  content: z.string(),
  created_at: z.iso.datetime({ offset: true }),
});
export type SessionMessageDTO = z.infer<typeof SessionMessageDTO>;

export const DeskQueueItem = z.object({
  session_id: Identifier,
  user_id: Identifier,
  ownership_state: OwnershipState,
  assigned_human_id: z.optional(z.nullable(Identifier)),
  ownership_version: PositiveIndex,
  handoff_reason_code: z.optional(z.nullable(HandoffReasonCode)),
  updated_at: z.iso.datetime({ offset: true }),
  handoff: z.optional(z.nullable(HandoffPackage)),
  messages: z.optional(z.array(SessionMessageDTO)),
  unread_notifications: z.optional(z.array(TaskNotificationDTO)),
});
export type DeskQueueItem = z.infer<typeof DeskQueueItem>;

export const FsmTransitionEvent = z.object({
  active_domains: z.array(AgentDomain),
  start_state: z.optional(z.nullable(FsmState)),
  end_state: FsmState,
  allowed_tools: z.array(z.string()),
  blocked_tools: z.array(z.string()),
  bound_order_id: z.nullable(z.string()),
  bound_item_id: z.nullable(z.string()),
});
export type FsmTransitionEvent = z.infer<typeof FsmTransitionEvent>;

export const GuardrailDecisionEvent = z.object({
  decision: GuardrailDecision,
});
export type GuardrailDecisionEvent = z.infer<typeof GuardrailDecisionEvent>;

export const HandoffTriggeredEvent = z.object({
  handoff_id: z.string(),
  ownership_state: OwnershipState,
  reason_code: HandoffReasonCode,
  handoff: z.nullable(HandoffPackage),
});
export type HandoffTriggeredEvent = z.infer<typeof HandoffTriggeredEvent>;

export const HealthStatus = z.object({
  status: z.enum(["ok","unmigrated","unavailable"]),
  db_connected: z.boolean(),
  schema_version: z.nullable(z.string()),
});
export type HealthStatus = z.infer<typeof HealthStatus>;

export const HumanDecideRequest = z.object({
  human_agent_id: Identifier,
  decision: HumanDecision,
  reason: Identifier,
  approved_refund_cents: z.optional(z.nullable(Cents)),
  message_to_buyer: z.optional(z.nullable(Identifier)),
});
export type HumanDecideRequest = z.infer<typeof HumanDecideRequest>;

export const HumanDecisionAuditDTO = z.object({
  approval_id: Identifier,
  session_id: Identifier,
  handoff_id: Identifier,
  human_agent_id: Identifier,
  decision: HumanDecision,
  reason: Identifier,
  approved_refund_cents: z.optional(z.nullable(Cents)),
  created_at: z.iso.datetime({ offset: true }),
});
export type HumanDecisionAuditDTO = z.infer<typeof HumanDecisionAuditDTO>;

export const HumanReplyRequest = z.object({
  human_agent_id: Identifier,
  message: Identifier,
});
export type HumanReplyRequest = z.infer<typeof HumanReplyRequest>;

export const OrderSummaryDTO = z.object({
  order_id: Identifier,
  user_id: Identifier,
  shop_id: Identifier,
  status: OrderStatus,
  paid_cents: Cents,
  created_at: z.iso.datetime({ offset: true }),
});
export type OrderSummaryDTO = z.infer<typeof OrderSummaryDTO>;

export const UploadKind = z.enum(["damaged_product","logistics_label","order_screenshot","waybill"]);
export type UploadKind = z.infer<typeof UploadKind>;

export const PresentedEvidence = z.object({
  kind_hint: z.nullable(UploadKind),
  simulated: z.boolean(),
  evidence: VisualEvidence,
});
export type PresentedEvidence = z.infer<typeof PresentedEvidence>;

export const ProductDTO = z.object({
  product_id: Identifier,
  shop_id: Identifier,
  name: z.string(),
  category: z.string(),
  return_policy_tag: z.string(),
  skus: z.array(SkuDTO),
});
export type ProductDTO = z.infer<typeof ProductDTO>;

export const ProductFilters = z.object({
  query: z.optional(z.nullable(z.string())),
  category: z.optional(z.nullable(z.string())),
  shop_id: z.optional(z.nullable(z.string())),
  min_price_cents: z.optional(z.nullable(z.int().check(z.gte(0)))),
  max_price_cents: z.optional(z.nullable(z.int().check(z.gte(0)))),
  limit: z.optional(z.int().check(z.gte(0))),
});
export type ProductFilters = z.infer<typeof ProductFilters>;

export const ResetSeedRequest = z.object({
  seed_file: BuiltinSeed,
});
export type ResetSeedRequest = z.infer<typeof ResetSeedRequest>;

export const SeedLoadResult = z.object({
  row_counts: z.record(z.string(), z.int()),
  anchor_time: z.iso.datetime({ offset: true }),
  db_state_hash: z.string(),
});
export type SeedLoadResult = z.infer<typeof SeedLoadResult>;

export const SessionMessagesResponse = z.object({
  session_id: Identifier,
  user_id: Identifier,
  ownership_state: OwnershipState,
  ownership_version: PositiveIndex,
  assigned_human_id: z.optional(z.nullable(Identifier)),
  handoff_id: z.optional(z.nullable(Identifier)),
  messages: z.optional(z.array(SessionMessageDTO)),
});
export type SessionMessagesResponse = z.infer<typeof SessionMessagesResponse>;

export const SessionOwnershipDTO = z.object({
  session_id: Identifier,
  user_id: Identifier,
  ownership_state: OwnershipState,
  assigned_human_id: z.optional(z.nullable(Identifier)),
  ownership_version: PositiveIndex,
  handoff_reason_code: z.optional(z.nullable(HandoffReasonCode)),
  updated_at: z.iso.datetime({ offset: true }),
});
export type SessionOwnershipDTO = z.infer<typeof SessionOwnershipDTO>;

export const StreamDoneEvent = z.object({
  session_id: z.string(),
  ownership_state: OwnershipState,
});
export type StreamDoneEvent = z.infer<typeof StreamDoneEvent>;

export const StreamErrorEvent = z.object({
  error_code: ErrorCode,
  message: z.string(),
});
export type StreamErrorEvent = z.infer<typeof StreamErrorEvent>;

export const WorkbenchAttachment = z.object({
  attachment_id: Identifier,
  mime_type: z.enum(["image/jpeg","image/png","image/webp"]),
  data_base64: Identifier,
  kind_hint: z.optional(z.nullable(UploadKind)),
});
export type WorkbenchAttachment = z.infer<typeof WorkbenchAttachment>;

export const StreamRequest = z.object({
  session_id: Identifier,
  user_id: Identifier,
  message: Identifier,
  attachments: z.optional(z.array(WorkbenchAttachment)),
  entry_context: z.optional(z.nullable(EntryContext)),
  wakeup_notification_id: z.optional(z.nullable(Identifier)),
  resume_service_task_id: z.optional(z.nullable(Identifier)),
});
export type StreamRequest = z.infer<typeof StreamRequest>;

export const TaskStackUpdateEvent = z.object({
  active_frame_id: z.nullable(z.string()),
  task_stack: z.array(TaskFrameSummary),
  disambiguation: z.nullable(DisambiguationCard),
  pending_service_tasks: z.array(ServiceTaskDTO),
  visual_evidence: z.array(PresentedEvidence),
});
export type TaskStackUpdateEvent = z.infer<typeof TaskStackUpdateEvent>;

export const TokenChunkEvent = z.object({
  text: z.string(),
});
export type TokenChunkEvent = z.infer<typeof TokenChunkEvent>;

export const ToolCallResultEvent = z.object({
  subtask_id: z.string(),
  domain: AgentDomain,
  stage: z.enum(["prepare","execute"]),
  result: ToolResult,
});
export type ToolCallResultEvent = z.infer<typeof ToolCallResultEvent>;

export const WorkbenchEvent = z.discriminatedUnion("event", [
  z.object({ event: z.literal("fsm_transition"), data: FsmTransitionEvent }),
  z.object({ event: z.literal("task_stack_update"), data: TaskStackUpdateEvent }),
  z.object({ event: z.literal("tool_call_result"), data: ToolCallResultEvent }),
  z.object({ event: z.literal("guardrail_decision"), data: GuardrailDecisionEvent }),
  z.object({ event: z.literal("db_diff_snapshot"), data: DbDiffSnapshotEvent }),
  z.object({ event: z.literal("handoff_triggered"), data: HandoffTriggeredEvent }),
  z.object({ event: z.literal("checkout_draft"), data: CheckoutDraftEvent }),
  z.object({ event: z.literal("token"), data: TokenChunkEvent }),
  z.object({ event: z.literal("done"), data: StreamDoneEvent }),
  z.object({ event: z.literal("error"), data: StreamErrorEvent }),
]);
export type WorkbenchEvent = z.infer<typeof WorkbenchEvent>;

const yuan = new Intl.NumberFormat("zh-CN", { style: "currency", currency: "CNY" });
export function formatCents(cents: number): string {
  const amount = BigInt(Cents.parse(cents));
  const fraction = String(amount % 100n).padStart(2, "0");
  return yuan.formatToParts(amount / 100n).map(part => part.type === "fraction" ? fraction : part.value).join("");
}
