"""Deterministic vision fixtures selected by opaque, in-memory keys."""

from collections.abc import Mapping

from shoppilot.config import Settings
from shoppilot.contracts.errors import ErrorCode, ShopPilotDomainError
from shoppilot.contracts.multimodal import EvidenceKind, ImageAttachment, VisualEvidence
from shoppilot.multimodal.parser import assess_evidence, parse_failure, validate_image


class FakeVisionEvidenceParser:
    def __init__(
        self, settings: Settings, fixtures: Mapping[str, VisualEvidence | None] | None = None
    ) -> None:
        self.settings = settings
        self.fixtures = dict(fixtures or {})

    def parse(self, attachment: ImageAttachment) -> VisualEvidence:
        image = validate_image(attachment, self.settings.vision_max_image_bytes)
        if image.attachment_id not in self.fixtures:
            return parse_failure(image.attachment_id, image.kind_hint)
        return self.parse_fixture(
            image.attachment_id, source_ref=image.attachment_id, kind_hint=image.kind_hint
        )

    def parse_fixture(
        self, attachment_id: str, *, source_ref: str, kind_hint: EvidenceKind | None = None
    ) -> VisualEvidence:
        try:
            evidence = self.fixtures[source_ref]
        except KeyError:
            raise ShopPilotDomainError(ErrorCode.VALIDATION_ERROR, "未知离线图片样例。") from None
        if evidence is None:
            return parse_failure(attachment_id, kind_hint)
        return assess_evidence(evidence, attachment_id, self.settings.vision_confidence_threshold)
