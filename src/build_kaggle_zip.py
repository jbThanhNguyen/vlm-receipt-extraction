"""Build kaggle_upload/vlm-mcocr.zip, the private Kaggle dataset used by notebooks 04, 06 and 07.

Contents: mcocr_train_df.csv, split.csv, scoring.py and train_images/.
Run from the project root after notebook 02 has written MC-OCR2021/split.csv:

    python src/build_kaggle_zip.py

Rebuild and upload a new dataset version whenever src/scoring.py changes.
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "MC-OCR2021"
OUT = ROOT / "kaggle_upload" / "vlm-mcocr.zip"


def main():
    files = [
        (DATA / "mcocr_train_df.csv", "mcocr_train_df.csv"),
        (DATA / "split.csv", "split.csv"),
        (ROOT / "src" / "scoring.py", "scoring.py"),
    ]
    files += [(p, f"train_images/{p.name}") for p in sorted((DATA / "train_images").glob("*.jpg"))]

    missing = [str(p) for p, _ in files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"missing: {missing}")

    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_STORED) as z:   # JPEGs are already compressed
        for path, name in files:
            z.write(path, name)
    print(f"{OUT} | {len(files)} files | {OUT.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
