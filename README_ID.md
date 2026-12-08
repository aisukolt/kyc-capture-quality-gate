# KYC Capture Quality Gate

[English](README.md) | **Bahasa Indonesia**

Proyek portofolio untuk posisi magang Data Scientist KYC. Sistem menolak foto dokumen
berkualitas rendah sebelum OCR atau verifikasi identitas serta menjelaskan alasan pengguna
perlu mengambil foto ulang.

## Cakupan

MVP mendeteksi lima masalah pengambilan gambar: blur, cahaya rendah, pantulan cahaya,
distorsi perspektif, dan dokumen terpotong atau terlalu kecil. Hasil analisis berisi keputusan
`pass` atau `recapture`, tingkat keyakinan tiap masalah, skor kualitas, dan latensi inferensi.

Proyek ini **bukan** sistem verifikasi identitas, liveness, pencocokan wajah, deteksi fraud,
atau integrasi Dukcapil.

## Kesesuaian dengan posisi

- Computer vision: klasifikasi multi-label dan penilaian kualitas foto dokumen.
- PyTorch: pelatihan MobileNetV3-Small dan evaluasi yang dapat direproduksi.
- Quantization: ekspor ONNX INT8 terkalibrasi dengan promotion gate yang jelas.
- Deployment: CLI, endpoint FastAPI, dan image Docker.
- Engineering: unit test, validasi upload, CI, data card, dan model card.
- Komunikasi bisnis: alasan foto ulang, false-reject rate, recapture recall, latensi, dan batasan produk.

## Data

Pelatihan memakai [SmartDoc-QA](https://zenodo.org/records/5293201), dataset foto dokumen dari
smartphone yang dapat diunduh publik untuk keperluan riset. [Lisensi dataset](https://navidomass.univ-lr.fr/smartdoc-qa/SmartDoc-QA/SmartDoc-QA_Dataset_License.pdf)
melarang redistribusi dan mewajibkan sitasi paper SmartDoc-QA. Karena itu, file dataset tidak
disimpan di repository ini. Parameter pengambilan gambar asli dipakai untuk label blur,
pencahayaan buruk, dan perspektif. Akurasi karakter Finereader dipakai sebagai target kualitas.
Korupsi sintetis deterministik menambahkan contoh glare dan dokumen terpotong yang tidak
tersedia di SmartDoc-QA.

Jangan menyimpan scan KTP asli atau data identitas privat di repository ini.

Lokasi dataset lokal yang dipakai saat pengembangan:

```text
E:\Datasets\SmartDoc-QA
```

Unduh dan ekstrak:

```powershell
python scripts/download_smartdoc.py --output-dir "E:\Datasets\SmartDoc-QA" --extract
```

Buat manifest deterministik dengan pemisahan berdasarkan dokumen sumber:

```powershell
python scripts/prepare_manifest.py `
  --data-dir "E:\Datasets\SmartDoc-QA\extracted" `
  --output "E:\Datasets\SmartDoc-QA\manifest.csv"
```

## Instalasi

Simpan environment dan cache di luar `C:`:

```powershell
python -m venv .venv
$env:PIP_CACHE_DIR = "E:\Datasets\.pip-cache"
$env:TORCH_HOME = "E:\Datasets\.torch"
.\.venv\Scripts\python -m pip install -e ".[dev]"
```

## Pelatihan

```powershell
.\.venv\Scripts\python -m kyc_capture_quality.train `
  --manifest "E:\Datasets\SmartDoc-QA\manifest.csv" `
  --output artifacts\model.pt `
  --epochs 5
```

## Evaluasi dan benchmark

```powershell
.\.venv\Scripts\python -m kyc_capture_quality.evaluate `
  --manifest "E:\Datasets\SmartDoc-QA\manifest.csv" `
  --checkpoint artifacts\model.pt
```

Metrik yang dilaporkan mencakup precision, recall, dan F1 tiap masalah; macro F1; recapture
recall; false-reject rate; MAE dan korelasi Pearson kualitas OCR; ukuran model; serta latensi
CPU p50/p95.

## Hasil

Model FP32 yang dilatih selama lima epoch menghasilkan **macro F1 0,9687**, **recapture recall
0,9972**, dan **korelasi Pearson kualitas OCR 0,8790** pada test set yang dokumen sumbernya
terpisah dari data pelatihan. False-reject rate masih **0,6667** pada hanya 36 sampel bersih,
sehingga prototipe ini belum siap dipakai di produksi.

Lihat [laporan benchmark lengkap](reports/BENCHMARK.md) untuk metrik tiap masalah, metodologi,
latensi, dan keputusan penerimaan atau penolakan INT8.

## Ekspor dan quantization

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

Kandidat INT8 berukuran lebih kecil, tetapi lebih lambat dan mengalami prediction drift yang
terlalu besar. Karena itu, demo tetap memakai FP32. INT8 dicatat sebagai eksperimen optimasi
yang ditolak, bukan model yang dipromosikan.

## Menjalankan aplikasi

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

## Desain

`QualityGate.analyze(image)` adalah satu-satunya antarmuka inferensi. `HeuristicQualityGate`
menyediakan baseline non-ML, sedangkan `TorchQualityGate` menyediakan inferensi model.
Pelatihan, threshold, preprocessing, dan detail model tetap tersembunyi di balik antarmuka ini.

## Batasan saat ini

- Label glare dan dokumen terpotong dibuat secara sintetis sehingga belum tentu mewakili kondisi nyata.
- Target kualitas OCR berasal dari laporan Finereader dalam dataset, bukan penilaian manusia.
- SmartDoc-QA berisi dokumen umum, bukan data e-KTP Indonesia.
- Versi pertama hanya memproses gambar diam. Pemilihan frame terbaik dari video ditunda sampai metrik gambar cukup kredibel.
