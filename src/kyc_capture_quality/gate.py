from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from .contracts import ISSUE_NAMES, Issue, QualityResult
from .data import build_transform
from .model import QualityModel


class HeuristicQualityGate:
    def __init__(self, issue_threshold: float = 0.5) -> None:
        self.issue_threshold = issue_threshold

    def analyze(self, image: Image.Image) -> QualityResult:
        started = perf_counter()
        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        gray = rgb.mean(axis=2)
        gradients = np.concatenate(
            [np.abs(np.diff(gray, axis=0)).ravel(), np.abs(np.diff(gray, axis=1)).ravel()]
        )
        sharpness = float(np.mean(gradients)) if gradients.size else 0.0
        brightness = float(gray.mean())
        glare_ratio = float((gray > 0.97).mean())
        probabilities = {
            "blur": float(np.clip((0.035 - sharpness) / 0.025, 0.0, 1.0)),
            "low_light": float(np.clip((0.32 - brightness) / 0.22, 0.0, 1.0)),
            "glare": float(np.clip(glare_ratio / 0.12, 0.0, 1.0)),
            "perspective": 0.0,
            "cutoff_or_too_small": 0.0,
        }
        issues = tuple(
            Issue(name, confidence)
            for name, confidence in probabilities.items()
            if confidence >= self.issue_threshold
        )
        quality_score = 1.0 - max(probabilities.values())
        return QualityResult(
            decision="recapture" if issues else "pass",
            quality_score=quality_score,
            issues=issues,
            latency_ms=(perf_counter() - started) * 1000,
            model_version="heuristic-v1",
        )


class TorchQualityGate:
    def __init__(
        self,
        checkpoint: Path,
        device: str = "cpu",
        issue_threshold: float = 0.5,
        quality_threshold: float = 0.5,
    ) -> None:
        self.device = torch.device(device)
        package = torch.load(checkpoint, map_location=self.device, weights_only=True)
        self.model = QualityModel(pretrained=False).to(self.device)
        self.model.load_state_dict(package["model"])
        self.model.eval()
        self.transform = build_transform()
        self.issue_threshold = issue_threshold
        self.quality_threshold = quality_threshold
        self.model_version = package.get("model_version", "mobilenetv3-small-v1")

    @torch.inference_mode()
    def analyze(self, image: Image.Image) -> QualityResult:
        started = perf_counter()
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        defect_logits, quality_logits = self.model(tensor)
        probabilities = torch.sigmoid(defect_logits)[0].cpu().tolist()
        quality_score = float(torch.sigmoid(quality_logits)[0, 0].cpu())
        issues = tuple(
            Issue(name, float(confidence))
            for name, confidence in zip(ISSUE_NAMES, probabilities, strict=True)
            if confidence >= self.issue_threshold
        )
        decision = "pass" if quality_score >= self.quality_threshold and not issues else "recapture"
        return QualityResult(
            decision=decision,
            quality_score=quality_score,
            issues=issues,
            latency_ms=(perf_counter() - started) * 1000,
            model_version=self.model_version,
        )
