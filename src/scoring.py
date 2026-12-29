"""
scoring.py - ground truth extraction and field-level scoring for MC-OCR 2021 receipts.

Fields: SELLER, ADDRESS, TIMESTAMP, TOTAL_COST

Scoring rules
- SELLER, ADDRESS : fuzzy string match (SequenceMatcher ratio >= thr) after normalisation
- TIMESTAMP       : compare (day, month, year); time of day is ignored
- TOTAL_COST      : integer value must match one of the ground-truth amounts
                    (every distinct amount >= 1,000 found in the label pieces)
- Field absent in ground truth : prediction must be empty / null ("null", "N/A" count as empty)

Known limitation: fuzzy matching can accept a different branch of the same chain when two
long addresses share most of their text (e.g. "VM+ QNH 86 Trần Phú ..." vs "VM+ QNH 590 Trần Phú ...").
"""
import re
import unicodedata
from difflib import SequenceMatcher

FIELDS = ["SELLER", "ADDRESS", "TIMESTAMP", "TOTAL_COST"]


# ---------- parsing ----------
def parse_row(row):
    """Split the '|||'-joined annotation columns into {field: [text pieces]}."""
    out = {f: [] for f in FIELDS}
    for t, l in zip(row["anno_texts"].split("|||"), row["anno_labels"].split("|||")):
        out[l].append(t)
    return out


# ---------- normalisation ----------
def norm_text(text):
    """NFC unicode, lowercase, collapse whitespace. None -> ''."""
    if text is None:
        return ""
    text = unicodedata.normalize("NFC", str(text)).lower()
    return re.sub(r"\s+", " ", text).strip()


def norm_money(s):
    """'74,000' / '7.000đ' / '16,200.00' -> int. No digits -> None."""
    if s is None:
        return None
    s = str(s).strip()
    s = re.sub(r"[.,]00$|(?<=\d{3})[.,]\d{2}$", "", s)   # drop decimals: 16,200.00 / 41,520.40
    s = re.sub(r"\D", "", s)                              # keep digits only
    return int(s) if s else None


DATE_DMY = re.compile(r"(?<!\d)(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4}|\d{2})(?!\d)")   # 13/08/2020, 21-05-20
DATE_YMD = re.compile(r"(?<!\d)(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})(?!\d)")         # 2020-08-13
DATE_COLON = re.compile(r"(?<!\d)(\d{1,2}):(\d{1,2}):(\d{4})(?!\d)")                   # 13:06:2020 (4-digit year only,
                                                                                    # so a time like 10:12:20 is never a date)


def norm_date(s):
    """First valid date in the string -> (day, month, year). None if absent.

    Accepts dd/mm/yyyy (separators / - .), ISO yyyy-mm-dd and dd:mm:yyyy.
    Candidates with an impossible day or month are skipped.
    """
    if s is None:
        return None
    s = str(s)
    candidates = [(int(d), int(mo), int(y)) for d, mo, y in DATE_DMY.findall(s)]
    candidates += [(int(d), int(mo), int(y)) for y, mo, d in DATE_YMD.findall(s)]
    candidates += [(int(d), int(mo), int(y)) for d, mo, y in DATE_COLON.findall(s)]
    for d, mo, y in candidates:
        if y < 100:
            y += 2000
        if 1 <= d <= 31 and 1 <= mo <= 12:
            return (d, mo, y)
    return None


# ---------- ground truth ----------
MONEY_RE = re.compile(
    r"\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{2})?"   # 74,000 | 5.799.546 | 16,200.00
    r"|\d{1,3}(?: \d{3})+(?![.,]\d)"          # 88 000 (space only; "2 400.000" is not 2400)
    r"|\d+"                                   # 7000
)
MIN_AMOUNT = 1000   # smaller numbers in a TOTAL_COST piece are item counts / codes, not totals


def amounts_in(text):
    """All plausible amounts (>= MIN_AMOUNT) found in a piece of text."""
    vals = (norm_money(tok) for tok in MONEY_RE.findall(str(text)))
    return [v for v in vals if v is not None and v >= MIN_AMOUNT]


def pred_amount(x):
    """Amount answered by the model: a number, or the first plausible amount in a string."""
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return int(round(x))
    k = re.fullmatch(r"\s*(\d+(?:[.,]\d+)?)\s*k\s*", str(x), re.IGNORECASE)   # "74k" -> 74000
    if k:
        return int(round(float(k.group(1).replace(",", ".")) * 1000))
    found = amounts_in(x)
    if found:
        return found[0]
    tokens = MONEY_RE.findall(str(x))
    return norm_money(tokens[0]) if tokens else None


def get_gt(row):
    """Ground truth of one receipt. TOTAL_COST is a sorted list of accepted amounts."""
    p = parse_row(row)
    gt = {f: (" ".join(p[f]) if p[f] else None) for f in ["SELLER", "ADDRESS", "TIMESTAMP"]}
    # a piece can hold several amounts ("23.600 23.600") -> read each one separately
    gt["TOTAL_COST"] = sorted({a for t in p["TOTAL_COST"] for a in amounts_in(t)})
    return gt


# ---------- scoring ----------
def text_sim(a, b):
    """Similarity in [0, 1] between two normalised strings."""
    return SequenceMatcher(None, norm_text(a), norm_text(b), autojunk=False).ratio()


EMPTY_WORDS = {"", "null", "none", "n/a", "na", "-", "không có", "không rõ"}


def is_empty(x):
    """None, '' or a placeholder such as 'null' / 'N/A' counts as no answer."""
    return x is None or norm_text(x) in EMPTY_WORDS


def score_receipt(pred, gt, thr=0.8):
    """Return {field: bool} for one receipt. `pred` is the model's dict (may miss keys)."""
    pred = pred or {}
    res = {}

    for f in ["SELLER", "ADDRESS"]:
        p = pred.get(f)
        res[f] = is_empty(p) if gt[f] is None else text_sim(p, gt[f]) >= thr

    p, g = pred.get("TIMESTAMP"), gt["TIMESTAMP"]
    if g is None:
        res["TIMESTAMP"] = is_empty(p)
    elif norm_date(g) is not None:
        res["TIMESTAMP"] = norm_date(p) == norm_date(g)
    else:
        res["TIMESTAMP"] = text_sim(p, g) >= thr

    p = pred.get("TOTAL_COST")
    res["TOTAL_COST"] = is_empty(p) if not gt["TOTAL_COST"] else pred_amount(p) in gt["TOTAL_COST"]
    return res
