from pathlib import Path

import torch
from PIL import Image

from kyc_capture_quality.gate import HeuristicQualityGate, TorchQualityGate
from kyc_capture_quality.model import QualityModel


def test_dark_image_requests_recapture() -> None:
    result = HeuristicQualityGate().analyze(Image.new("RGB", (128, 128), "black"))
    assert result.decision == "recapture"
    assert "low_light" in {issue.name for issue in result.issues}
    assert 0.0 <= result.quality_score <= 1.0


def test_torch_gate_loads_checkpoint_and_returns_contract(tmp_path: Path) -> None:
    checkpoint = tmp_path / "model.pt"
    torch.save(
        {"model": QualityModel(pretrained=False).state_dict(), "model_version": "test-v1"},
        checkpoint,
    )
    result = TorchQualityGate(checkpoint).analyze(Image.new("RGB", (128, 128), "white"))
    assert result.decision in {"pass", "recapture"}
    assert result.model_version == "test-v1"
    assert 0.0 <= result.quality_score <= 1.0

