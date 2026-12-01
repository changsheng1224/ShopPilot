"""Evidence required to register a dispute for human adjudication."""

from dataclasses import dataclass
from typing import Literal

from shoppilot.contracts.dto import ShipmentDTO
from shoppilot.contracts.multimodal import VisualEvidence

type DisputeKind = Literal["damage", "refusal", "merchant_breach"]


@dataclass(frozen=True)
class EvidenceRequirements:
    rule: str
    missing: tuple[str, ...]


def _tracking_key(number: str) -> str:
    return "".join(number.split()).casefold()


def assess_dispute_evidence(
    kind: DisputeKind | None,
    *,
    buyer_statement: str | None,
    promise: str | None,
    actual: str | None,
    tracking_no: str | None,
    shipments: tuple[ShipmentDTO, ...],
    images: tuple[VisualEvidence, ...],
) -> EvidenceRequirements:
    missing: list[str] = []
    if kind is None:
        return EvidenceRequirements("DISPUTE_TRIAGE：争议类别由人工核实。", ("争议类型及情况说明",))
    if kind == "merchant_breach":
        if not promise:
            missing.append("商家具体承诺")
        if not actual:
            missing.append("实际履约情况")
        return EvidenceRequirements(
            "MERCHANT_BREACH_REVIEW：人工核对承诺与履约情况。", tuple(missing)
        )

    if not buyer_statement:
        missing.append("货损情况说明" if kind == "damage" else "拒签情况说明")
    records = [s for s in shipments if kind == "damage" or s.status == "refused"]
    if tracking_no:
        records = [s for s in records if _tracking_key(s.tracking_no) == _tracking_key(tracking_no)]
    labels = {
        _tracking_key(e.tracking_no)
        for e in images
        if e.kind == "waybill"
        and e.tracking_no
        and not e.needs_human_review
        and e.injection_risk == "none"
    }
    if labels:
        records = [s for s in records if _tracking_key(s.tracking_no) in labels]
    if len(records) != 1:
        missing.append("可关联的订单运单号" if kind == "damage" else "与订单匹配的拒签物流记录")
    if kind == "damage":
        if not any(
            e.kind == "damaged_product" and not e.needs_human_review and e.injection_risk == "none"
            for e in images
        ):
            missing.append("可辨认的货损图片")
        rule = "DAMAGE_EVIDENCE_REVIEW：人工结合货损说明、运单与图片核实责任。"
    else:
        rule = "REFUSAL_EVIDENCE_REVIEW：人工核对拒签说明及承运方记录。"
    return EvidenceRequirements(rule, tuple(missing))
