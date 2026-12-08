import torch

from kyc_capture_quality.contracts import ISSUE_NAMES
from kyc_capture_quality.model import QualityModel, quality_loss


def test_model_output_and_loss() -> None:
    model = QualityModel(pretrained=False).eval()
    images = torch.zeros(2, 3, 224, 224)
    defects, quality = model(images)
    assert defects.shape == (2, len(ISSUE_NAMES))
    assert quality.shape == (2, 1)
    loss = quality_loss(defects, quality, torch.zeros_like(defects), torch.ones_like(quality))
    assert torch.isfinite(loss)

