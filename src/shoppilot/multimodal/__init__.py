"""Image evidence adapters for commerce conversations."""

from collections.abc import Mapping

from shoppilot.config import Settings
from shoppilot.contracts.multimodal import VisualEvidence
from shoppilot.multimodal.fake import FakeVisionEvidenceParser
from shoppilot.multimodal.parser import (
    ModelVisionEvidenceParser,
    VisionEvidenceParserProtocol,
    visual_evidence_for_prompt,
)


def create_vision_evidence_parser(
    settings: Settings, *, fixtures: Mapping[str, VisualEvidence | None] | None = None
) -> VisionEvidenceParserProtocol:
    if settings.llm_provider == "fake":
        return FakeVisionEvidenceParser(settings, fixtures)
    return ModelVisionEvidenceParser(settings)


__all__ = [
    "FakeVisionEvidenceParser",
    "ModelVisionEvidenceParser",
    "VisionEvidenceParserProtocol",
    "create_vision_evidence_parser",
    "visual_evidence_for_prompt",
]
