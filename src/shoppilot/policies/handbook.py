"""Render the policy supplied to the single-agent commerce benchmark."""

from decimal import Decimal

from shoppilot.contracts.config import PolicyConfig


def render_policy_handbook(policy: PolicyConfig) -> str:
    cap = Decimal(policy.auto_refund_max_cents).scaleb(-2)
    rates = "、".join(
        f"{name} 按 {Decimal(rate).scaleb(-2).normalize():f}% 支付"
        for name, rate in sorted(policy.vip_pay_rate_bps.items())
    )
    clawback = (
        "重新计算并扣回失效优惠" if policy.clawback_broken_full_reduction else "保留原满减优惠"
    )
    return "\n".join(
        (
            f"签收后 {policy.return_window_days} 天内可申请无理由退货；"
            f"类目 {', '.join(sorted(policy.non_returnable_categories))} 或标签 "
            f"{', '.join(sorted(policy.non_returnable_tags))} 不适用无理由退换。",
            f"质量原因 {', '.join(sorted(policy.quality_reason_codes))} 超出无理由期限、"
            f"仍在 {policy.quality_warranty_days} 天质保内时交人工复核；超期按资格工具结果解释。"
            f"原因 {', '.join(sorted(policy.human_review_reason_codes))} 需要人工核实。",
            f"同一订单累计商品退款自动审批上限为 {cap.normalize():f} 元，超额转人工。"
            "退换前核实订单、子项、原因和资格。换货选择同款同价且有库存的目标规格，现金金额为零。",
            f"退款先按单行及原因取报价，有效期 {policy.quote_ttl_minutes} 分钟。"
            f"拆单退货导致满减门槛不再满足时{clawback}。以报价的商品和原运费分项为准。",
            f"结算按工具核算店券、平台券与会员价，{rates}；最低实付 {policy.min_payable_cents} 分。"
            "仅可生成配单草稿，买家自行确认支付，禁止代客下单或扣款。",
            "只为当前买家处理本人订单。未发货的开放订单可申请改址或取消，须复核订单状态和在途售后。"
            "已发货应说明物流处理方式。买家改意或切换订单时重新核对。",
            "提交退款、换货、取消或改址前说明方案并取得买家明确确认。成功回执才表示已办理；"
            "提交申请与退款到账是不同状态。禁止口头承诺免单、红包或额外赔付。",
            "货损或物流争议先核对凭证并登记工单。强烈投诉、争议仲裁、超权限或多次未解决时，"
            "使用 transfer_to_human 提交原因和摘要，告知买家已转接并等待人工跟进。",
        )
    )
