# Vietnamese Receipt Extraction with Qwen3-VL

Read a photo of a Vietnamese receipt and get back the **seller, address, date and total** as JSON,
using an open vision-language model (Qwen3-VL-4B) – zero-shot and after LoRA fine-tuning.

## What is this?

A small end-to-end VLM project on **MC-OCR 2021** (RIVF 2021 challenge, 1,153 labelled mobile photos of receipts):
data checks → train / val / test split → a tested scoring script → zero-shot baseline → LoRA fine-tuning → error analysis.

**Input:** a receipt photo. **Output** (illustrative values):

```json
{
  "SELLER": "SIEU THI ABC",
  "ADDRESS": "123 Nguyen Trai, Q.1, TP.HCM",
  "TIMESTAMP": "Ngày: 10/08/2020 11:05",
  "TOTAL_COST": "38,000"
}
```

### Results (test, 173 receipts, run once)

Accuracy in %. Time per receipt on a Kaggle T4. LoRA: r = 16, 2 epochs on 807 receipts.

| Setting | SELLER | ADDRESS | TIMESTAMP | TOTAL_COST | All 4 | Valid JSON | s / receipt |
|---|---|---|---|---|---|---|---|
| Zero-shot | 57.8 | 68.2 | 86.7 | 83.8 | 40.5 | 100 | 6.2 |
| LoRA | **89.6** | **90.2** | **87.9** | **85.0** | **71.1** | 99.4 | 10.1 |

On val (used for analysis): zero-shot 64.2 / 63.0 / 86.1 / 80.9, all 4 = 45.7; LoRA 86.7 / 87.9 / 85.5 / 82.1, all 4 = 69.9.

### Key findings

- **LoRA adds +31 points on "all 4 fields correct" on test** (40.5 → 71.1; +24 on val), almost entirely by learning
  the dataset's annotation conventions for SELLER and ADDRESS: on test 96 answers fixed, 3 broken.
- **Dates and totals barely change.** The base model already reads them well; most remaining misses are label problems
  (51 misses are fields the label leaves empty while the model gives an answer; in a manual check, 2 of 4 wrong totals were wrong labels).
- **Cost:** fine-tuning took ~1.5 h on a free Kaggle T4 and trains 0.7 % of the weights (33 M); the unmerged adapter makes inference ~50 % slower.

## How to use?

### Quick start: extract one receipt

Needs a CUDA GPU (about 10 GB) and `pip install torch transformers peft pillow`.
`models/lora_qwen3vl4b_receipts` is the adapter from notebook 06 (not in git, see *Reproduce*); call `load()` without it for zero-shot.

```python
import sys; sys.path.insert(0, "src")
from extract import load, extract

model, processor = load("models/lora_qwen3vl4b_receipts")
result = extract(model, processor, "my_receipt.jpg")      # use_lora=False -> same model, zero-shot
print(result["fields"], result["seconds"], "s")
```

`src/extract.py` uses the same prompt, image size and greedy decoding as the evaluation notebooks.

### Demo app

Gradio app: upload a photo and compare the LoRA and zero-shot answers side by side.

```bash
pip install gradio
python app/app.py --adapter models/lora_qwen3vl4b_receipts --share
```

No local GPU? Run `notebooks/08_demo_kaggle.ipynb` on Kaggle (T4, interactive **Run All**) and open the printed `gradio.live` link.

### Reproduce the experiments

1. **Get the data.** MC-OCR 2021 is for research use only and needs registration with the organisers (VNDAG).
   Put `mcocr_train_df.csv` and `train_images/` in `MC-OCR2021/`.
2. **Local setup** (CPU is enough for steps 3, 4 and 6):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Linux / macOS: source .venv/bin/activate
   pip install -r requirements.txt
   ```
3. Run the notebooks in order:

| Notebook | Where | What it does |
|---|---|---|
| `01_eda.ipynb` | local | Label format, data-quality checks, cleaning decisions |
| `02_split.ipynb` | local | 70 / 15 / 15 split (seed 42) → `MC-OCR2021/split.csv` |
| `03_scoring.ipynb` | local | Scoring rules (`src/scoring.py`) and their tests |
| – | local | `python src/build_kaggle_zip.py`, then upload the zip as a **private** Kaggle dataset `vlm-mcocr` |
| `04_zero_shot_kaggle.ipynb` | Kaggle T4 | Zero-shot baseline on val (~20 min) |
| `05_error_analysis.ipynb` | local | Re-score saved answers, sort errors into buckets |
| `06_finetune_lora_kaggle.ipynb` | Kaggle T4 | LoRA training (~1.5 h) + val score; download the adapter |
| `07_test_kaggle.ipynb` | Kaggle T4 | Upload the adapter as dataset `vlm-lora-adapter`; scores both settings on test, once (~50 min) |
| `08_demo_kaggle.ipynb` | Kaggle T4 | Gradio demo with a public link |

On Kaggle: GPU T4, Internet on, attach the datasets, **Run All**. Download `/kaggle/working` outputs into `results/` before the session stops.

<details>
<summary><b>Scoring rules</b></summary>

| Field | Counted correct when |
|---|---|
| SELLER, ADDRESS | Fuzzy match ≥ 0.8 after Unicode / case / whitespace normalisation |
| TIMESTAMP | Same day, month and year (time ignored) |
| TOTAL_COST | The amount equals one of the amounts ≥ 1,000 in the label |
| Field missing from the label | Prediction is empty / `null` / `N/A` |

</details>

<details>
<summary><b>What fine-tuning changed (val)</b></summary>

| Field | Fixed by LoRA | Broken by LoRA | Still wrong |
|---|---|---|---|
| SELLER | 41 | 2 | 21 |
| ADDRESS | 44 | 1 | 20 |
| TIMESTAMP | 0 | 1 | 24 |
| TOTAL_COST | 2 | 0 | 31 |

- Manual check of 4 remaining TOTAL_COST misses: 2 wrong labels (receipt shows 39,000 / 87,500.00, label says 89,000 / 7,500),
  1 photo with two receipts (the model read the other one), 1 genuine misread (38,000 → 36,000).
- The TIMESTAMP drop (−0.6) is one receipt whose label holds only a time ("Thời gian 16 26 50").

</details>

<details>
<summary><b>Data notes and limitations</b></summary>

- 2 receipts without labels dropped, 1 mistyped label fixed → 1,153 receipts.
- Some labels are noisy (e.g. phone numbers labelled as address); kept as they are.
- The same stores appear in train, val and test, so scores are likely optimistic for unseen stores.
- Fuzzy matching can accept a different branch of the same chain when two long addresses share most of their text.
- The official public-test images have no labels, so all evaluation uses the labelled split.
- Greedy decoding can loop: on 1 test receipt the LoRA model repeated a digit until the 256-token limit, giving invalid JSON.
  A repetition penalty would likely fix it but was not tuned, to keep the test run untouched.

</details>

<details>
<summary><b>Project structure</b></summary>

```
├── src/
│   ├── scoring.py            # ground truth + scoring (used locally and on Kaggle)
│   ├── extract.py            # load the model (+ LoRA) and extract one receipt
│   └── build_kaggle_zip.py   # builds the Kaggle dataset zip
├── app/
│   └── app.py                # Gradio demo
├── notebooks/                # 01–08, see the table above
├── results/                  # saved model answers and training log
├── MC-OCR2021/               # data (not in git)
├── models/                   # LoRA adapter (not in git)
└── kaggle_upload/            # zip for Kaggle (not in git)
```

</details>

## License

MC-OCR 2021 is released for research use only; registration with the organisers (VNDAG) is required.
The data is not redistributed in this repository.
