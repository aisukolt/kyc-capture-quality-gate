from __future__ import annotations

import torch


def quality_regression_metrics(
    predicted_scores: torch.Tensor, target_scores: torch.Tensor
) -> dict[str, float]:
    predicted = predicted_scores.flatten().float()
    targets = target_scores.flatten().float()
    mae = torch.mean(torch.abs(predicted - targets))
    predicted_centered = predicted - predicted.mean()
    targets_centered = targets - targets.mean()
    denominator = torch.linalg.vector_norm(predicted_centered) * torch.linalg.vector_norm(
        targets_centered
    )
    pearson = (
        torch.sum(predicted_centered * targets_centered) / denominator
        if denominator > 1e-8
        else torch.tensor(0.0)
    )
    return {"mae": float(mae), "pearson": float(pearson)}


def classification_metrics(
    probabilities: torch.Tensor,
    targets: torch.Tensor,
    quality_scores: torch.Tensor,
    threshold: float = 0.5,
) -> dict[str, object]:
    predictions = probabilities >= threshold
    truth = targets >= 0.5
    true_positive = (predictions & truth).sum(dim=0).float()
    false_positive = (predictions & ~truth).sum(dim=0).float()
    false_negative = (~predictions & truth).sum(dim=0).float()
    precision = true_positive / (true_positive + false_positive).clamp_min(1)
    recall = true_positive / (true_positive + false_negative).clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-8)

    bad_capture = truth.any(dim=1)
    predicted_recapture = predictions.any(dim=1) | (quality_scores.flatten() < threshold)
    bad_count = bad_capture.sum().clamp_min(1)
    good_count = (~bad_capture).sum().clamp_min(1)
    recapture_recall = (predicted_recapture & bad_capture).sum().float() / bad_count
    false_reject_rate = (predicted_recapture & ~bad_capture).sum().float() / good_count

    return {
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
        "macro_f1": float(f1.mean()),
        "recapture_recall": float(recapture_recall),
        "false_reject_rate": float(false_reject_rate),
        "recapture_samples": int(bad_capture.sum()),
        "clean_samples": int((~bad_capture).sum()),
    }

