# Benchmark report

Run date: 2026-12-08

CPU: AMD Ryzen 5 6600H

Runtime: Python 3.12.10, PyTorch 2.14.1+cu126, ONNX Runtime 1.32.0

## Test protocol

- Group-disjoint SmartDoc-QA test split: 852 source captures from six unseen documents.
- Effective test set: 2,556 samples after deterministic glare and cut-off variants.
- Decision threshold: 0.5 for each defect and the OCR-quality score.
- CPU model latency excludes image decoding and preprocessing.

## PyTorch FP32 results

| Metric | Result |
|---|---:|
| Macro F1 | 0.9687 |
| Recapture recall | 0.9972 |
| False-reject rate | 0.6667 |
| OCR-quality MAE | 0.0979 |
| OCR-quality Pearson correlation | 0.8790 |
| CPU latency p50 / p95 | 5.29 / 11.96 ms |
| Checkpoint size | 4.13 MB |

| Issue | Precision | Recall | F1 |
|---|---:|---:|---:|
| Blur | 0.8570 | 0.8845 | 0.8705 |
| Low light | 1.0000 | 0.9981 | 0.9990 |
| Glare (synthetic) | 1.0000 | 0.9930 | 0.9965 |
| Perspective | 0.9647 | 0.9977 | 0.9809 |
| Cut-off / too small (synthetic) | 0.9965 | 0.9965 | 0.9965 |

The test set contains 2,520 recapture and only 36 clean samples. The model falsely rejects
24 of those 36 clean samples. Therefore the strong recapture recall does not justify production
use: the threshold needs calibration on a larger, representative clean set.

## ONNX quantization experiment

The comparison uses 128 deterministic test samples after ten warm-up runs per model.

| Model | Size | CPU p50 | CPU p95 |
|---|---:|---:|---:|
| ONNX FP32 | 4.02 MB | 1.70 ms | 3.16 ms |
| ONNX INT8 (static QDQ) | 1.34 MB | 5.06 ms | 6.90 ms |

Mean absolute FP32-to-INT8 output delta: **0.4507**.

Decision: reject this INT8 candidate. It is 66.8% smaller, but is about 3x slower at p50 on
this CPU and changes predictions too much. The deployable demo remains FP32. Quantization-aware
training or a different execution target should be evaluated before promoting INT8.

## Reproduce

```powershell
python -m kyc_capture_quality.evaluate `
  --manifest "E:\Datasets\SmartDoc-QA\manifest.csv" `
  --checkpoint artifacts\model.pt `
  --batch-size 32 --workers 4 --device cpu `
  --output artifacts\benchmark.json

python -m kyc_capture_quality.benchmark_onnx `
  --fp32 artifacts\model-fp32.onnx `
  --int8 artifacts\model-int8.onnx `
  --manifest "E:\Datasets\SmartDoc-QA\manifest.csv" `
  --samples 128 --output artifacts\onnx-benchmark.json
```
