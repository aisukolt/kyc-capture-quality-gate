from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal, Protocol

from PIL import Image

ISSUE_NAMES = ("blur", "low_light", "glare", "perspective", "cutoff_or_too_small")


@dataclass(frozen=True)
class Issue:
    name: str
    confidence: float


@dataclass(frozen=True)
class QualityResult:
    decision: Literal["pass", "recapture"]
    quality_score: float
    issues: tuple[Issue, ...]
    latency_ms: float
    model_version: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class QualityGate(Protocol):
    def analyze(self, image: Image.Image) -> QualityResult: ...

