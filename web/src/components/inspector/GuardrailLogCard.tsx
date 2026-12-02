import type { GuardrailDecision } from "../../types/workbench";
import { Card, StatusBadge } from "../ui/Primitives";

const actions = { regenerate: "重新生成", safe_template: "安全模板", escalate: "转人工" };
const milliseconds = new Intl.NumberFormat("zh-CN", { maximumSignificantDigits: 4 });

export function GuardrailLogCard({ guards }: { guards: GuardrailDecision[] }) {
  return <Card title="护栏决策">
    {!guards.length ? <p>本轮尚无护栏决策。</p> : <div className="ledger-scroll"><table>
      <thead><tr>{["层别", "规则", "违规类型", "动作", "耗时", "原因"].map(name => <th key={name}>{name}</th>)}</tr></thead>
      <tbody>{guards.map(({ layer, allowed, rule_id, violation_type, fallback_action, latency_ms, detail }, index) => {
        const fallback = fallback_action && fallback_action !== "none" ? actions[fallback_action] : null;
        const intervention = !allowed || Boolean(fallback);
        return <tr key={index} className={intervention ? "guard-intervention" : undefined}>
          <th scope="row">{layer}</th><td>{rule_id ?? "—"}</td><td>{violation_type ?? "—"}</td>
          <td><StatusBadge tone={intervention ? "danger" : "active"}>{allowed ? "放行" : "拦截"}{fallback && " · " + fallback}</StatusBadge></td>
          <td className="latency">{milliseconds.format(latency_ms)} ms</td><td>{detail ?? "—"}</td>
        </tr>;
      })}</tbody></table></div>}
  </Card>;
}
