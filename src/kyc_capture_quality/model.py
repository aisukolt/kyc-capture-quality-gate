from __future__ import annotations

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from .contracts import ISSUE_NAMES


class QualityModel(nn.Module):
    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v3_small(weights=weights)
        feature_size = backbone.classifier[0].in_features
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.head = nn.Sequential(
            nn.Linear(feature_size, 128),
            nn.Hardswish(),
            nn.Dropout(p=0.2),
            nn.Linear(128, len(ISSUE_NAMES) + 1),
        )

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.avgpool(self.features(images)).flatten(1)
        outputs = self.head(features)
        return outputs[:, : len(ISSUE_NAMES)], outputs[:, len(ISSUE_NAMES) :]


def quality_loss(
    defect_logits: torch.Tensor,
    quality_logits: torch.Tensor,
    defect_targets: torch.Tensor,
    quality_targets: torch.Tensor,
) -> torch.Tensor:
    defect_loss = nn.functional.binary_cross_entropy_with_logits(defect_logits, defect_targets)
    score_loss = nn.functional.smooth_l1_loss(torch.sigmoid(quality_logits), quality_targets)
    return defect_loss + 0.5 * score_loss

