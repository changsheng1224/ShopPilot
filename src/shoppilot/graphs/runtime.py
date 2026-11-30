"""Own one complete buyer turn, from admission to the persisted graph response."""

from _thread import LockType
from collections.abc import Callable
from datetime import UTC, datetime
from threading import Lock
from weakref import WeakValueDictionary

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from sqlalchemy.orm import Session

from shoppilot.config import Settings
from shoppilot.contracts.common import MutationResult
from shoppilot.contracts.config import PolicyConfig, load_policy_config
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.fsm import ChatRequest, ChatResponse, FsmTurnTrace
from shoppilot.graphs.after_sales_fsm import build_after_sales_graph, invoke_after_sales_turn
from shoppilot.graphs.tool_binder import StateToolBinder
from shoppilot.llm import ChatModelProtocol
from shoppilot.services.queries_orders import get_user
from shoppilot.tools import ToolContext

# Waiters keep a strong reference until they leave, so idle session IDs need no cleanup.
_session_locks: WeakValueDictionary[str, LockType] = WeakValueDictionary()
_registry_lock = Lock()


def utc_now() -> datetime:
    return datetime.now(UTC)


class ChatService:
    def __init__(
        self,
        session_factory: Callable[[], Session],
        checkpointer: SqliteSaver,
        chat_model: ChatModelProtocol,
        settings: Settings,
        *,
        policy: PolicyConfig | None = None,
        clock: Callable[[], datetime] = utc_now,
    ) -> None:
        self._sessions = session_factory
        self._policy = policy if policy is not None else load_policy_config()
        self._clock = clock
        self._binder = StateToolBinder()
        self._graph = build_after_sales_graph(
            chat_model, settings=settings, binder=self._binder, checkpointer=checkpointer
        )

    def chat(self, request: ChatRequest, *, debug_fsm: bool = False) -> ChatResponse:
        with _registry_lock:
            lock = _session_locks.get(request.session_id)
            if lock is None:
                lock = Lock()
                _session_locks[request.session_id] = lock
        with lock, self._sessions() as session:
            if get_user(session, request.user_id) is None:
                raise ShopPilotDomainError(ErrorCode.NOT_FOUND, "未找到会话。")
            cfg: RunnableConfig = {"configurable": {"thread_id": request.session_id}}
            prior = self._graph.get_state(cfg)
            state = invoke_after_sales_turn(
                self._graph,
                {
                    "user_message": request.message,
                    "turn_index": prior.values.get("turn_index", 0) + 1,
                },
                cfg,
                ToolContext(
                    session, now=self._clock(), policy=self._policy, actor_user_id=request.user_id
                ),
                prior=prior,
            )
            raw_receipt = state.get("mutation_receipt")
            receipt = MutationResult.model_validate(raw_receipt) if raw_receipt else None
            return ChatResponse(
                session_id=request.session_id,
                reply=state["reply"],
                fsm_state=state["fsm_state"],
                allowed_tools=self._binder.allowed_tool_names(
                    state["fsm_state"], state.get("intent")
                ),
                bound_order_id=state.get("bound_order_id"),
                bound_item_id=state.get("bound_item_id"),
                entity_id=receipt.entity_id if receipt else None,
                trace=FsmTurnTrace.model_validate(state["turn_trace"]) if debug_fsm else None,
            )
