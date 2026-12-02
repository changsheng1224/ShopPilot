"""Compare matched benchmark runs and render the archived evidence."""

import json
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from html import escape
from pathlib import Path

from shoppilot.contracts.ablation import (
    AblationComparisonReport,
    BatchRunRecordDTO,
    CaseDiffHighlight,
    CategoryMetrics,
    MetricDelta,
    TrialRecordDTO,
)
from shoppilot.contracts.simulation import EvalTrajectory
from shoppilot.eval.metrics import (
    CATEGORIES,
    COMPLEX_CATEGORIES,
    VERDICTS,
    summarize_system_run,
    trial_inventory,
)

RATES = (
    "pass_at_1",
    "scenario_mean_pass_at_1",
    "pass_at_k",
    "pass_power_k",
    "policy_violation_rate",
    "db_mismatch_rate",
    "complex_after_sales_fcr",
    "unnecessary_handoff_rate",
    "missed_handoff_rate",
)
COSTS = (
    "p50_turn_latency_ms",
    "p95_turn_latency_ms",
    "avg_cost_per_session_usd",
    "avg_tokens_per_session",
)
METRICS = (*RATES, "critical_security_breaches", *COSTS)
COUNTS = ("total_scenarios", "completed_trials", "infra_error_trials", "skipped_trials")


def _equal(field: str, baseline: object, candidate: object) -> None:
    if baseline != candidate:
        raise ValueError(f"{field}: baseline={baseline!r}, shoppilot={candidate!r}")


def _check_pair(
    a: BatchRunRecordDTO,
    left: Sequence[TrialRecordDTO],
    b: BatchRunRecordDTO,
    right: Sequence[TrialRecordDTO],
) -> None:
    if (a.system_name, b.system_name) != ("single_agent_react", "shoppilot"):
        raise ValueError(f"system_name: baseline={a.system_name}, shoppilot={b.system_name}")
    for field in (
        "dataset_version",
        "trials_per_scenario",
        "offline",
        "model_id",
        "temperature",
        "simulator_model",
    ):
        _equal(field, getattr(a, field), getattr(b, field))
    _equal(
        "scenario inventory",
        sorted(trial_inventory(a, left).items()),
        sorted(trial_inventory(b, right).items()),
    )
    if not left:
        raise ValueError("Cannot verify an empty scenario inventory")
    for field in ("scenario_hashes", "llm_base_url_hash", "eval_max_turns", "llm_vision_model"):
        _equal(field, a.config_json.get(field), b.config_json.get(field))
    missing = []
    for run, rows in ((a, left), (b, right)):
        valid = Counter(row.scenario_id for row in rows if row.status == "completed")
        for key in sorted({row.scenario_id for row in rows}):
            if valid[key] < run.trials_per_scenario:
                missing.append(f"{run.system_name} {key} {valid[key]}/{run.trials_per_scenario}")
    if missing:
        raise ValueError("Incomplete scenarios: " + ", ".join(missing))


def _deltas(left: CategoryMetrics, right: CategoryMetrics) -> dict[str, MetricDelta]:
    deltas = {}
    for name in METRICS:
        a: float | None = getattr(left, name)
        b: float | None = getattr(right, name)
        if a is not None and b is not None:
            diff = b - a
            deltas[name] = MetricDelta(
                absolute=diff * (100 if name in RATES else 1), relative=diff / a if a else None
            )
    return deltas


def _priority(row: TrialRecordDTO) -> tuple[int, int]:
    result = row.result
    assert result is not None
    if result.critical_security_breach:
        rank = 0
    elif result.policy_compliant is False:
        rank = 1
    elif result.db_assertions_passed is False:
        rank = 2
    else:
        rank = 3
    return rank, row.trial_index


def _detail(rows: Sequence[TrialRecordDTO]) -> tuple[str, ...]:
    details = []
    for row in rows:
        result = row.result
        assert result is not None
        if result.objective_verdict != "pass":
            reasons = "；".join(result.failed_assertion_details) or str(result.objective_verdict)
            details.append(f"t{row.trial_index} {result.objective_verdict} · {reasons}")
    return tuple(details)


def _excerpt(row: TrialRecordDTO) -> str:
    if row.trace_path is None:
        return "缺少对话轨迹"
    try:
        trace = EvalTrajectory.model_validate_json(Path(row.trace_path).read_bytes())
    except (OSError, ValueError):
        return "缺少可核验的对话轨迹"
    result = row.result
    if (
        result is None
        or trace.scenario_id != row.scenario_id
        or not trace.turns
        or len(trace.turns) != result.turns
        or (result.turn_latencies_ms and trace.turn_latencies_ms != result.turn_latencies_ms)
    ):
        return "缺少与该试次匹配的对话轨迹"
    indices = {
        int(match[1])
        for detail in result.failed_assertion_details
        if (match := re.match(r"turn (\d+)\b", detail))
    }
    turn = next((t for t in trace.turns if t.turn_index in indices), trace.turns[-1])
    return (
        f"第 {turn.turn_index} 轮，买家「{turn.buyer_message[:240]}」，"
        f"客服「{turn.assistant_reply[:240]}」"
    )


def _diff(row: TrialRecordDTO) -> str:
    result = row.result
    assert result is not None
    changes = []
    for table, records in sorted(result.db_diff.items()):
        for key, change in sorted(records.items()):
            fields = []
            for name, values in sorted(change["fields"].items()):
                before = json.dumps(values["before"], ensure_ascii=False, sort_keys=True)
                after = json.dumps(values["after"], ensure_ascii=False, sort_keys=True)
                fields.append(f"{name}: {before} → {after}")
            changes.append(f"{table}[{key}] {change['operation']} ({', '.join(fields)})")
    return "；".join(changes) or "无数据库变更"


def _case(left: Sequence[TrialRecordDTO], right: Sequence[TrialRecordDTO]) -> CaseDiffHighlight:
    failed = [row for row in right if row.objective_verdict != "pass"]
    if failed:
        b = min(failed, key=_priority)
        a = next((row for row in left if row.trial_index == b.trial_index), left[0])
    else:
        a = min((row for row in left if row.objective_verdict != "pass"), key=_priority)
        b = next((row for row in right if row.trial_index == a.trial_index), right[0])
    assert a.objective_verdict and b.objective_verdict
    return CaseDiffHighlight(
        scenario_id=a.scenario_id,
        category=a.category,
        baseline_verdict=a.objective_verdict,
        shoppilot_verdict=b.objective_verdict,
        summary=f"基线 t{a.trial_index} {_excerpt(a)}；ShopPilot t{b.trial_index} {_excerpt(b)}",
        baseline_failures=_detail(left),
        shoppilot_failures=_detail(right),
        db_diff_summary=f"基线 {_diff(a)}；ShopPilot {_diff(b)}",
        baseline_trace_path=a.trace_path,
        shoppilot_trace_path=b.trace_path,
    )


def _groups(rows: Sequence[TrialRecordDTO]) -> dict[str, list[TrialRecordDTO]]:
    groups: dict[str, list[TrialRecordDTO]] = defaultdict(list)
    for row in sorted(rows, key=lambda row: row.trial_index):
        if row.status == "completed":
            groups[row.scenario_id].append(row)
    return groups


def compare_benchmark_runs(
    baseline_run: BatchRunRecordDTO,
    baseline_trials: Sequence[TrialRecordDTO],
    shoppilot_run: BatchRunRecordDTO,
    shoppilot_trials: Sequence[TrialRecordDTO],
) -> AblationComparisonReport:
    _check_pair(baseline_run, baseline_trials, shoppilot_run, shoppilot_trials)
    a = summarize_system_run(baseline_run, baseline_trials)
    b = summarize_system_run(shoppilot_run, shoppilot_trials)
    left, right = _groups(baseline_trials), _groups(shoppilot_trials)
    wins = []
    bad = []
    for key in sorted(right):
        if any(r.objective_verdict != "pass" for r in right[key]):
            bad.append(_case(left[key], right[key]))
        else:
            failed = [_priority(r)[0] for r in left[key] if r.objective_verdict != "pass"]
            if failed:
                wins.append((min(failed), key))
    return AblationComparisonReport(
        baseline=a,
        shoppilot=b,
        metric_deltas=_deltas(a, b),
        category_deltas={
            c: _deltas(a.category_breakdown[c], b.category_breakdown[c]) for c in CATEGORIES
        },
        top_wins=tuple(_case(left[key], right[key]) for _, key in sorted(wins)[:5]),
        shoppilot_bad_cases=tuple(bad),
    )


def _cell(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    # Archived conversation text is evidence, including any Markdown links proposed by a model.
    entities = str.maketrans({"|": "&#124;", "[": "&#91;", "]": "&#93;", "\n": " ", "\r": " "})
    return escape(str(value)).translate(entities)


def _table_row(*values: object) -> str:
    return "| " + " | ".join(_cell(v) for v in values) + " |"


def _metrics_table(
    a: CategoryMetrics,
    b: CategoryMetrics,
    deltas: dict[str, MetricDelta],
    *,
    complex_fcr: bool = True,
) -> list[str]:
    lines = ["| 指标 | 单 Agent | ShopPilot | 绝对变化 | 相对变化 |", "|---|---:|---:|---:|---:|"]
    for key in (*COUNTS, *METRICS):
        if key == "complex_after_sales_fcr" and not complex_fcr:
            continue
        d = deltas.get(key)
        absolute = f"{d.absolute:+.6g}" + (" pp" if key in RATES else "") if d else None
        relative = f"{d.relative:+.2%}" if d and d.relative is not None else None
        values = [getattr(system, key) for system in (a, b)]
        if key in RATES:
            values = [f"{v:.2%}" if v is not None else None for v in values]
        lines.append(_table_row(key, *values, absolute, relative))
    for verdict in VERDICTS:
        lines.append(
            _table_row(
                f"verdict_counts · {verdict}",
                a.verdict_counts[verdict],
                b.verdict_counts[verdict],
                None,
                None,
            )
        )
    return lines


def _case_lines(cases: Sequence[CaseDiffHighlight]) -> list[str]:
    lines = []
    for case in cases:
        lines.extend(
            [
                f"### {_cell(case.scenario_id)}",
                "",
                _cell(case.summary),
                "",
                _table_row("系统", "裁决", "失败明细", "轨迹"),
                "|---|---|---|---|",
                _table_row(
                    "单 Agent",
                    case.baseline_verdict,
                    "；".join(case.baseline_failures) or "无",
                    case.baseline_trace_path,
                ),
                _table_row(
                    "ShopPilot",
                    case.shoppilot_verdict,
                    "；".join(case.shoppilot_failures) or "无",
                    case.shoppilot_trace_path,
                ),
                "",
                _cell(case.db_diff_summary),
                "",
            ]
        )
    return lines or ["无", ""]


def render_ablation_markdown(report: AblationComparisonReport) -> str:
    a, b = report.baseline, report.shoppilot
    lines = [
        "# ShopPilot 消融对比报告",
        "",
        "## 实验配置",
        "",
        "| 配置 | 单 Agent | ShopPilot |",
        "|---|---|---|",
    ]
    for key in (
        "system_name",
        "dataset_version",
        "trials_per_scenario",
        "offline",
        "model_id",
        "temperature",
        "simulator_model",
    ):
        lines.append(_table_row(key, getattr(a, key), getattr(b, key)))
    lines.extend(
        ["", "## 总指标", "", *_metrics_table(a, b, report.metric_deltas), "", "## 分类别指标", ""]
    )
    regressions = []
    for c in CATEGORIES:
        delta = report.category_deltas[c]
        lines.extend(
            [
                f"### {c}",
                "",
                *_metrics_table(
                    a.category_breakdown[c],
                    b.category_breakdown[c],
                    delta,
                    complex_fcr=c in COMPLEX_CATEGORIES,
                ),
                "",
            ]
        )
        for name in COSTS:
            if name in delta and delta[name].absolute > 0:
                regressions.append(f"- {c} · {name} +{delta[name].absolute:.6g}")
    lines.extend(
        [
            "## 工程代价退化",
            "",
            *(regressions or ["无可核实的升高项"]),
            "",
            "## Top 5 典型胜出案例",
            "",
            *_case_lines(report.top_wins),
            "## ShopPilot Bad Case",
            "",
            *_case_lines(report.shoppilot_bad_cases),
        ]
    )
    return "\n".join(lines)
