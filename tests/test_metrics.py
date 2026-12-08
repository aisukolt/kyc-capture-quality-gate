import torch

from kyc_capture_quality.metrics import classification_metrics


def test_perfect_predictions_have_perfect_metrics() -> None:
    targets = torch.cat((torch.eye(5), torch.zeros(1, 5)))
    probabilities = targets.clone()
    quality = torch.tensor([[0.1]] * 5 + [[0.9]])
    metrics = classification_metrics(probabilities, targets, quality)
    assert metrics["macro_f1"] == 1.0
    assert metrics["recapture_recall"] == 1.0
    assert metrics["false_reject_rate"] == 0.0

