# Fake Prescription Detection (Offline Hybrid Pipeline)

Fully offline synthetic prescription generator, Tesseract OCR + rule engine verifier, doctor-wise dataset splitter, and PyTorch CNN forensics trainer. No hospital data or paid APIs required.

## Fake Type Mapping (Hybrid Architecture)

| Fake type | Primary detector | Secondary / ML option |
|---|---|---|
| `unregistered_reg_no` | Rule engine (`R1_UNREGISTERED_DOCTOR` vs `mock_registry.csv`) | No ML needed |
| `dose_tampered` | Rule engine (`R5_DOSE_OUT_OF_RANGE` vs `drugs.csv`, `>1.20x max_dose`) | No ML needed |
| `future_date` | Rule engine (`R3_FUTURE_DATE`) | No ML needed |
| `missing_stamp_sign` | Visual checks (`R7_MISSING_STAMP`, `R8_MISSING_SIGNATURE`) | Optional CNN / YOLO on real photos |
| `stamp_mismatch` | Stamp blue-ink isolation + tilt deskew + OCR (`R9_STAMP_MISMATCH`) | Optional CNN |
| `pasted_text_edit` | Line marker/font/seam checks (`R10`) + `R5`/`R6` | `train_forensics_cnn.py` (`ela` / `rgb_ela`) |

## Project Structure

- `generate_dataset.py` — Cross-platform synthetic generator (auto-discovers Windows/Linux/macOS fonts, uses `Faker("en_IN")` when installed with built-in Indian fallback, supports `--rich-scan`, logs exact rendered ground truth into `labels.csv`).
- `verifier/`
  - `registry.py` — Modular CSV doctor registry & drug catalog loaders (swappable for SQLite / NMC / RxNorm API later).
  - `ocr_extractor.py` — Tesseract auto-discovery (including nested Windows install dirs), projection-variance deskewing, word-level OCR, field extraction, and header-crop `reg_no` fallback.
  - `visual_checks.py` — Blue circular stamp detection, ring removal + tilt-estimated stamp OCR, dark-ink signature detection (works when overlapping the blue stamp), and medicine-row tampering cues.
  - `rule_engine.py` — Explainable scoring across rules `R1`–`R10`.
- `evaluate.py` — Benchmarks classification metrics, per-`fake_type` recall, and field extraction accuracy against `labels.csv` (`report.json`, `predictions.csv`, `confusion_matrix.png`).
- `predict.py` — Single-image CLI verifier (`--json` supported).
- `make_splits.py` — Leak-free doctor-wise 70% / 15% / 15% split using `GroupShuffleSplit` on `orig_reg_no` (asserts zero doctor overlap across splits).
- `train_forensics_cnn.py` — PyTorch trainer (`small_cnn`, `resnet18`, `efficientnet_b0`) with `rgb`, `ela`, and `rgb_ela` (grayscale + ELA + high-pass noise residual) inputs, class-weighted loss, validation-F1 checkpointing, and optional `--external-test`.

## Setup

Optional (recommended isolated virtual environment):

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

If Tesseract is installed in a non-standard folder, set `$env:TESSERACT_CMD="C:\path\to\tesseract.exe"` (common Windows paths, including nested `C:\Program Files\Tesseract-OCR\tesseract.exe\tesseract.exe`, are auto-discovered).

## Recommended Training Workflow

### 1. Generate 3000-image training dataset + separate-seed test set

```powershell
# Main dataset (1500 real + 1500 fake, ~250 per fake type)
python generate_dataset.py --n_real 1500 --n_fake 1500 --seed 42 --rich-scan --out dataset_3k

# Completely separate test set (different seed)
python generate_dataset.py --n_real 250 --n_fake 250 --seed 99 --rich-scan --out test_dataset
```

### 2. Doctor-wise Train / Val / Test Split (70 / 15 / 15)

For `1500 real + 1500 fake = 3000` images, target counts are:
- **Train (70%)**: `~2100` (`~1050 real`, `~1050 fake`, `~175` per fake type)
- **Validation (15%)**: `~450` (`~225 real`, `~225 fake`, `~37–38` per fake type)
- **Test (15%)**: `~450` (`~225 real`, `~225 fake`, `~37–38` per fake type)

Exact counts vary slightly because `GroupShuffleSplit` keeps every doctor's images in a single split.

```powershell
# Full dataset split
python make_splits.py --dataset dataset_3k --out splits

# Visual-only subset for CNN forensics ablation (real + 3 visual fake types)
python make_splits.py --dataset dataset_3k --out splits_visual --visual-only
```

### 3. Evaluate OCR + Rule Engine Baseline

```powershell
python evaluate.py --dataset dataset --save-dir eval_results
python predict.py dataset/fake/fake_00005.png
```

### 4. Train CNN Forensics Model (Ablation: `rgb` vs `ela` vs `rgb_ela`)

```powershell
# Offline CPU-friendly baseline
python train_forensics_cnn.py --dataset dataset_3k --splits splits_visual `
    --arch small_cnn --mode rgb_ela --epochs 15 --external-test test_dataset `
    --out models/small_cnn_ela

# Stronger backbone (add --pretrained if internet/weights cache available)
python train_forensics_cnn.py --dataset dataset_3k --splits splits_visual `
    --arch resnet18 --mode rgb_ela --epochs 15 --external-test test_dataset `
    --out models/resnet18_ela
```

## Verified Benchmark (`dataset/`, 60 real + 60 fake, `seed=2026`)

| Metric | Score |
|---|---|
| Accuracy | **99.17%** (`TN=59, FP=1, FN=0, TP=60`) |
| Precision (fake) | **98.36%** |
| Recall (fake) | **100.00%** |
| F1 (fake) | **99.17%** |
| `unregistered_reg_no` recall | **10/10 (100%)** |
| `missing_stamp_sign` recall | **10/10 (100%)** |
| `dose_tampered` recall | **10/10 (100%)** |
| `future_date` recall | **10/10 (100%)** |
| `pasted_text_edit` recall | **10/10 (100%)** |
| `stamp_mismatch` recall | **10/10 (100%)** |
| Header `reg_no` exact match | **97.50%** |
| Date exact match | **99.17%** |
| Doctor name fuzzy >= 85% | **100.00%** |
| Medicine name recall / dose exact | **100.00% / 99.16%** |
| Stamp presence / signature presence | **100.00% / 99.17%** |
| Stamp `reg_no` readable / exact | **83.64% / 78.18%** |

Only false positive: `real/real_00031.png` (`KMC-71251` read as `KMC-712511` due to a trailing OCR speck).

## Limitations (Synthetic-to-Real Gap)

- All current images are synthetic printed layouts. Scores on synthetic data (95%–99%+) will **not** transfer directly to noisy handwritten or photographed real prescriptions.
- `--rich-scan` adds uneven lighting, mild perspective jitter, and JPEG recompression, which helps robustness, **not** full real-world diversity.
- Always report results on synthetic data separately from a held-out test set of 20–30 de-identified (blurred personal details) real prescription photos, and clearly note that production deployment would swap `CSVDoctorRegistry` for an authorized NMC/State Medical Council source with DPDP Act compliance.
