# Vietnamese Receipt Information Extraction with Vision-Language Models

Extract **seller, address, date and total amount** from photos of Vietnamese receipts with an
open vision-language model (VLM), and measure how well it does – first zero-shot, then after fine-tuning.

Dataset: **MC-OCR 2021** (RIVF 2021 challenge) – 1,155 labelled mobile-captured receipts.

## Pipeline

| Stage | Notebook | What it does | Status |
|---|---|---|---|
| 1 | `notebooks/01_eda.ipynb` | Label format, data-quality checks, cleaning decisions | ✅ |
| 2 | `notebooks/02_split.ipynb` | Reproducible 70 / 15 / 15 train / val / test split | ✅ |
| 3 | `notebooks/03_scoring.ipynb` + `src/scoring.py` | Ground truth extraction and field-level scoring rules, with tests | ✅ |
| 4 | `notebooks/04_zero_shot_kaggle.ipynb` | Zero-shot baseline with Qwen3-VL-4B-Instruct on val (Kaggle T4) | ✅ |
| 5 | `notebooks/05_error_analysis.ipynb` | Re-score saved answers, bucket errors (label missing / convention / near miss / model error) | ✅ |
| 6 | `notebooks/06_finetune_lora_kaggle.ipynb` | LoRA fine-tuning on train (Kaggle T4), compare with baseline on val | ✅ |
| 7 | `notebooks/07_test_kaggle.ipynb` | One-time test-set score, zero-shot vs LoRA (Kaggle T4) | ⏳ |
| 8 | – | Demo app | ⬜ |

## Scoring

| Field | Rule |
|---|---|
| SELLER, ADDRESS | Fuzzy string match ≥ 0.8 after Unicode / case / whitespace normalisation |
| TIMESTAMP | Same (day, month, year); time of day ignored |
| TOTAL_COST | Integer amount equals one of the amounts (≥ 1,000) in the label |
| Field absent from label | Prediction must be empty / `null` / `N/A` |

Reported metrics: per-field accuracy, all-4-fields accuracy, valid-JSON rate, seconds per receipt.

## Results (val, 173 receipts)

Valid JSON: 100 %. Accuracy in %. Scores use the fixed scorer (see `05_error_analysis.ipynb`).

| Model | Setting | SELLER | ADDRESS | TIMESTAMP | TOTAL_COST | All 4 | s / receipt |
|---|---|---|---|---|---|---|---|
| Qwen3-VL-4B-Instruct | zero-shot | 64.2 | 63.0 | 86.1 | 80.9 | 45.7 | 6.3 (T4) |
| Qwen3-VL-4B-Instruct | LoRA r=16, 2 epochs | **86.7** | **87.9** | 85.5 | **82.1** | **69.9** | 9.6 (T4, adapter not merged) |

### What fine-tuning changed (val)

| Field | Fixed by LoRA | Broken by LoRA | Still wrong |
|---|---|---|---|
| SELLER | 41 | 2 | 21 |
| ADDRESS | 44 | 1 | 20 |
| TIMESTAMP | 0 | 1 | 24 |
| TOTAL_COST | 2 | 0 | 31 |

- LoRA learned the annotation conventions (e.g. `VinCommerce` as SELLER, how much of the address to keep).
- Most remaining errors are label problems: 51 of the remaining misses are fields the label leaves empty although the receipt shows them.
- Manual check of 4 remaining TOTAL_COST misses: 2 labels are wrong (receipt shows 39,000 / 87,500.00, label says 89,000 / 7,500),
  1 photo contains two receipts (model read the other one), 1 genuine misread (38,000 → 36,000).
- The TIMESTAMP drop (−0.6) is a single receipt whose label holds only a time ("Thời gian 16 26 50").

## Data notes

- 2 receipts without labels dropped, 1 mistyped label fixed → 1,153 receipts.
- Some labels are noisy (e.g. phone numbers labelled as address); kept and listed as a limitation.
- The same stores appear many times across train / val / test, so scores may be optimistic for unseen stores.
- Fuzzy matching can accept a different branch of the same chain when two long addresses share most of their text.
- The public-test images (`val_images/`) have no labels, so all evaluation uses the labelled split.

## Project structure

```
├── README.md
├── requirements.txt
├── src/
│   └── scoring.py            # ground truth + scoring (used locally and on Kaggle)
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_split.ipynb
│   ├── 03_scoring.ipynb
│   ├── 04_zero_shot_kaggle.ipynb
│   ├── 05_error_analysis.ipynb
│   ├── 06_finetune_lora_kaggle.ipynb
│   └── 07_test_kaggle.ipynb
├── results/                  # saved model answers (val_zero_shot.csv, val_finetuned.csv, train_log.csv)
├── models/                   # LoRA adapter (not in git)
├── MC-OCR2021/               # data (not in git)
└── kaggle_upload/            # zip uploaded as a private Kaggle dataset (not in git)
```

## How to run

Local (stages 1–3):

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
Then run the notebooks in `notebooks/` in order.

Kaggle (stage 4): upload `kaggle_upload/vlm-mcocr.zip` as a **private** dataset, import
`04_zero_shot_kaggle.ipynb`, enable GPU T4 + Internet, Run All.
If `src/scoring.py` changes, rebuild the zip so Kaggle uses the same scoring code.

## License

MC-OCR 2021 is released for research use only; registration with the organisers (VNDAG) is required.
The data is not redistributed in this repository.
