# Model card

## Intended use

Pre-OCR document capture quality screening. Output supports a recapture prompt; it must not decide identity, eligibility, fraud, credit, or KYC approval.

## Architecture

MobileNetV3-Small backbone with one five-label defect head and one scalar quality head.

## Inputs and outputs

Input is one RGB document image resized to 224 x 224. Output contains defect probabilities for blur, low light, glare, perspective, and cut-off or too-small capture, plus a quality score from 0 to 1.

## Evaluation

Publish per-label precision, recall, F1, macro F1, recapture recall, false-reject rate, OCR-quality MAE and Pearson correlation, CPU latency, size, and quantization delta. Keep the test split group-disjoint from training.

The current five-epoch model and the rejected INT8 experiment are documented in
[`reports/BENCHMARK.md`](reports/BENCHMARK.md). The FP32 model is the demo candidate; neither
artifact is approved for production KYC use.

## Limitations

No production validation exists. Synthetic glare and cut-off corruption can differ from real capture defects. Finereader character accuracy is only a proxy for downstream usability. Dataset domain does not establish e-KTP readiness. Thresholds require calibration against product costs and real, consented data.

