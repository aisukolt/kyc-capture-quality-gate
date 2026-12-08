# KYC Capture Quality Gate

**English** | [Bahasa Indonesia](README_ID.md)

Portfolio project for a KYC Data Scientist internship. It rejects low-quality document captures before OCR or identity verification and explains why a recapture is needed.

## Scope

MVP detects five capture problems: blur, low light, glare, perspective distortion, and a cut-off or too-small document. It returns `pass` or `recapture`, issue confidence, a quality score, and inference latency.

This project is **not** an identity-verification, liveness, face-matching, fraud-detection, or Dukcapil-integration system.

## Role alignment

- Computer vision: multi-task document quality classification and scoring.
- PyTorch: MobileNetV3-Small training and reproducible evaluation.
- Quantization: calibrated ONNX INT8 export with an explicit promotion gate.
- Deployment: CLI, FastAPI endpoint, and Docker image.
- Engineering: unit tests, upload validation, CI, data card, and model card.
- Business communication: recapture reasons, false-reject rate, recapture recall, latency, and explicit product limitations.

## Data

Training uses [SmartDoc-QA](https://zenodo.org/records/5293201), a publicly downloadable smartphone-captured document dataset provided for research use. Its [dataset license](https://navidomass.univ-lr.fr/smartdoc-qa/SmartDoc-QA/SmartDoc-QA_Dataset_License.pdf) prohibits redistribution and requires citation of the SmartDoc-QA paper, so this repository contains no dataset files. Real capture parameters label blur, poor lighting, and perspective; Finereader character accuracy supplies the quality target. Deterministic synthetic corruption adds glare and cut-off examples that SmartDoc-QA does not contain.

No real KTP scans or private identity data belong in this repository.

Local dataset location used for development:

```text
E:\Datasets\SmartDoc-QA
```

Download and extract:

```powershell
python scripts/download_smartdoc.py --output-dir "E:\Datasets\SmartDoc-QA" --extract
```

Build a deterministic, group-aware manifest after extraction:

```powershell
python scripts/prepare_manifest.py `
  --data-dir "E:\Datasets\SmartDoc-QA\extracted" `
  --output "E:\Datasets\SmartDoc-QA\manifest.csv"
```

## Setup

Keep the environment and caches off `C:`:

```powershell
python -m venv .venv
$env:PIP_CACHE_DIR = "E:\Datasets\.pip-cache"
$env:TORCH_HOME = "E:\Datasets\.torch"
.\.venv\Scripts\python -m pip install -e ".[dev]"
```

## Train

```powershell
.\.venv\Scripts\python -m kyc_capture_quality.train `
  --manifest "E:\Datasets\SmartDoc-QA\manifest.csv" `
  --output artifacts\model.pt `
  --epochs 5
```

## Evaluate and benchmark

```powershell
.\.venv\Scripts\python -m kyc_capture_quality.evaluate `
  --manifest "E:\Datasets\SmartDoc-QA\manifest.csv" `
  --checkpoint artifacts\model.pt
```

Reported metrics include per-issue precision, recall, F1, macro F1, recapture recall, false-reject rate, OCR-quality MAE and Pearson correlation, model size, and CPU p50/p95 latency.

## Results

The five-epoch FP32 model reached **0.9687 macro F1**, **0.9972 recapture recall**, and
**0.8790 OCR-quality Pearson correlation** on the group-disjoint test set. Its false-reject
rate is **0.6667** on only 36 clean samples, so this prototype is not production-ready.

See the [full benchmark report](reports/BENCHMARK.md) for per-issue metrics, methodology,
latency, and the INT8 accept/reject decision.

## Export and quantize

```powershell
.\.venv\Scripts\python -m kyc_capture_quality.export `
  --checkpoint artifacts\model.pt `
  --output artifacts\model-fp32.onnx

.\.venv\Scripts\python -m kyc_capture_quality.quantize `
  --model artifacts\model-fp32.onnx `
  --manifest "E:\Datasets\SmartDoc-QA\manifest.csv" `
  --output artifacts\model-int8.onnx

.\.venv\Scripts\python -m kyc_capture_quality.benchmark_onnx `
  --fp32 artifacts\model-fp32.onnx `
  --int8 artifacts\model-int8.onnx `
  --manifest "E:\Datasets\SmartDoc-QA\manifest.csv"
```

The measured INT8 candidate is smaller but slower and has excessive prediction drift, so the
demo deliberately deploys FP32. This is a failed optimization experiment, not a promoted model.

## Run

CLI:

```powershell
kyc-quality path\to\document.jpg --checkpoint artifacts\model.pt
```

HTTP:

```powershell
$env:KYC_MODEL_PATH = "artifacts\model.pt"
uvicorn kyc_capture_quality.api:app --host 0.0.0.0 --port 8000
```

```powershell
curl.exe -F "file=@path\to\document.jpg" http://localhost:8000/v1/analyze
```

## Design

`QualityGate.analyze(image)` is the only inference interface. `HeuristicQualityGate` provides a non-ML baseline; `TorchQualityGate` provides learned inference. Training, thresholds, preprocessing, and model details stay behind that seam.

## Current limitations

- Glare and cut-off labels are synthetic and may not transfer perfectly.
- The OCR-quality target comes from Finereader reports bundled with the dataset; it is not a human quality rating.
- SmartDoc-QA is generic document data, not Indonesian e-KTP data.
- The first release handles still images. Video best-frame selection is intentionally deferred until image metrics are credible.

