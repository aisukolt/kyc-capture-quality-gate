import pytest
import torch

from kyc_capture_quality.metrics import classification_metrics, quality_regression_metrics


def test_perfect_predictions_have_perfect_metrics() -> None:
    targets = torch.cat((torch.eye(5), torch.zeros(1, 5)))
    probabilities = targets.clone()
    quality = torch.tensor([[0.1]] * 5 + [[0.9]])
    metrics = classification_metrics(probabilities, targets, quality)
    assert metrics["macro_f1"] == 1.0
    assert metrics["recapture_recall"] == 1.0
    assert metrics["false_reject_rate"] == 0.0
    assert metrics["recapture_samples"] == 5
    assert metrics["clean_samples"] == 1


def test_quality_regression_metrics_for_perfect_scores() -> None:
    targets = torch.tensor([[0.2], [0.5], [0.9]])

    metrics = quality_regression_metrics(targets.clone(), targets)

    assert metrics["mae"] == 0.0
    assert metrics["pearson"] == pytest.approx(1.0)

