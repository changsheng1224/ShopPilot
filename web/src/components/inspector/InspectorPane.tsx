import { useWorkbench } from "../../state/workbenchStore";
import { EmptyState } from "../ui/Primitives";
import { DbDiffTable } from "./DbDiffTable";
import { FsmToolCard } from "./FsmToolCard";
import { GuardrailLogCard } from "./GuardrailLogCard";
import { TaskStackCard } from "./TaskStackCard";
import "./inspector.css";

export function InspectorPane() {
  const { state, turn } = useWorkbench();
  if (!state.session) return <EmptyState variant="trace" title="等待运行轨迹">
    对话开始后，可查看本轮工具调用、护栏决策与数据库变更。
  </EmptyState>;
  return <div className="inspector">
    <FsmToolCard fsm={turn.fsm} tools={turn.tools} />
    <TaskStackCard stack={turn.stack} />
    <GuardrailLogCard guards={turn.guards} />
    <DbDiffTable key={state.session.session_id} snapshot={state.snapshot}
      turnDiff={turn.database?.diff ?? null} refreshDiff={state.refreshDiff} />
  </div>;
}
