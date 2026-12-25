import csv
import re
import unicodedata
from collections import Counter
from decimal import Decimal
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix


DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "2x2"


def read_csv(filename: str) -> list[dict[str, str]]:
    with (DATA_DIR / filename).open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file, strict=True))


THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
CURRENCIES = {"บาท": "THB", "THB": "THB", "จ๊าด": "MMK", "MMK": "MMK"}
SCALES = {"พัน": 1_000, "หมื่น": 10_000, "แสน": 100_000, "ล้าน": 1_000_000}
NUMBER = r"(?<![0-9.,])[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?(?![0-9.,])"
CURRENCY = r"บาท|THB(?![A-Za-z])|จ๊าด|MMK(?![A-Za-z])"

MONEY = re.compile(
    rf"(?:(?P<low>{NUMBER})[ \t]*[-–—][ \t]*)?"
    rf"(?P<value>{NUMBER})[ \t]*(?P<scale>พัน|หมื่น|แสน|ล้าน)?[ \t]*"
    rf"(?P<currency>{CURRENCY})"
)
CURRENCY_LABEL = re.compile(rf"\((?P<currency>{CURRENCY})\)[ \t]*(?P<value>{NUMBER})")
TABLE_CURRENCY = re.compile(rf"\((?P<currency>{CURRENCY})(?:ต่อ[^)]*)?\)$")
BAHT_DAILY_LIMIT = re.compile(
    rf"บาท[ \t]*/[ \t]*(?:รายการ|ครั้ง)[ \t]+สูงสุด[ \t]*"
    rf"(?P<value>{NUMBER})[ \t]*/[ \t]*วัน"
)


def parse_amount(value: str, scale: str = "") -> Decimal:
    return Decimal(value.replace(",", "")) * SCALES.get(scale, 1)


def money_amounts(text: str) -> set[tuple[str, Decimal]]:
    normalized = unicodedata.normalize("NFKC", text).translate(THAI_DIGITS)
    amounts = set()

    for match in MONEY.finditer(normalized):
        currency = CURRENCIES[match["currency"]]
        scale = match["scale"] or ""
        amounts.add((currency, parse_amount(match["value"], scale)))
        if match["low"]:
            amounts.add((currency, parse_amount(match["low"], scale)))

    for match in CURRENCY_LABEL.finditer(normalized):
        amounts.add((CURRENCIES[match["currency"]], parse_amount(match["value"])))

    for match in BAHT_DAILY_LIMIT.finditer(normalized):
        amounts.add(("THB", parse_amount(match["value"])))

    # A bare number in a pipe-delimited table can inherit its column's currency.
    table_currencies = {}
    for line in normalized.splitlines():
        if "|" not in line:
            table_currencies.clear()
            continue
        for column, cell in enumerate(line.strip().strip("|").split("|")):
            cell = cell.strip()
            header = TABLE_CURRENCY.search(cell)
            if header:
                table_currencies[column] = CURRENCIES[header["currency"]]
            elif column in table_currencies and re.fullmatch(NUMBER, cell):
                amounts.add((table_currencies[column], parse_amount(cell)))

    return amounts


def difference_flags(
    removed_by_group: Counter[str], added_by_group: Counter[str]
) -> tuple[int, int]:
    # Within a group, a new value can replace one removed value.
    unmatched_removals = removed_by_group - added_by_group
    return int(bool(unmatched_removals)), int(bool(added_by_group))


def amount_differences(source_text: str, summary_text: str) -> tuple[int, int]:
    source = money_amounts(source_text)
    summary = money_amounts(summary_text)
    removed = Counter(currency for currency, _ in source - summary)
    added = Counter(currency for currency, _ in summary - source)
    return difference_flags(removed, added)


BOUND_OPERATORS = {
    "น้อยกว่าหรือเท่ากับ": "<=",
    "มากกว่าหรือเท่ากับ": ">=",
    "ไม่เกิน": "<=",
    "สูงสุด": "<=",
    "ภายใน": "<=",
    "ไม่ต่ำกว่า": ">=",
    "ไม่น้อยกว่า": ">=",
    "อย่างน้อย": ">=",
    "ขั้นต่ำ": ">=",
    "ตั้งแต่": ">=",
    "ครบ": ">=",
    "ถึง": ">=",
    "น้อยกว่า": "<",
    "ต่ำกว่า": "<",
    "ไม่ครบ": "<",
    "ไม่ถึง": "<",
    "มากกว่า": ">",
    "นานกว่า": ">",
    "เกินกว่า": ">",
    "เกิน": ">",
    "หลัง": ">",
    "ทุกๆ": "every",
    "ทุก": "every",
}
BOUND_PREFIX = re.compile(
    rf"(?P<operator>{'|'.join(sorted(BOUND_OPERATORS, key=len, reverse=True))})[ \t]*$"
)
PERCENT = re.compile(rf"(?P<value>{NUMBER})[ \t]*%")
DURATION = re.compile(
    rf"(?P<value>{NUMBER})[ \t]*"
    r"(?P<unit>วันทำการ|รอบบัญชี|ชั่วโมง|ชม\.?|สัปดาห์|เดือน|นาที|วัน|ปี|ครั้ง|รายการ)"
)
PER_UNIT = re.compile(
    r"(?:ต่อ[ \t]*|/[ \t]*|ราย(?=วัน|เดือน|ปี))"
    r"(?P<unit>รายการ|ครั้ง|บัญชี|บัตร|วันทำการ|สัปดาห์|เดือน|ชั่วโมง|วัน|ปี)"
    r"|(?P<unit_before_lah>ครั้ง|เดือน|ปี|วัน|ชั่วโมง)ละ"
)
UNIT_ALIASES = {"ครั้ง": "รายการ", "ชม": "ชั่วโมง", "ชม.": "ชั่วโมง"}
ORDINAL = re.compile(rf"รายการที่[ \t]*(?P<value>{NUMBER})")
COUNT_WINDOW = re.compile(r"(?:ของ(?P<of>เดือน|สัปดาห์)|(?P<same>เดือน|สัปดาห์)เดียวกัน)")
SCOPE = re.compile(r"ต่อ[ \t]*(?:1[ \t]*)?(?P<unit>รายผู้ฝาก|ผู้ฝาก|สาขา|สถาบันการเงิน)")
ONE_DEPOSITOR_SCOPE = re.compile(r"(?:ของ|สำหรับ)[ \t]*ผู้ฝาก[ \t]*(?:หนึ่ง|1)[ \t]*ราย")
SAME_INSTITUTION_SCOPE = re.compile(
    r"(?<!ไม่)(?<!ไม่นับ)(?<!ไม่ต้อง)(?<!ไม่ต้องนับ)(?:นับ)?รวม[ \t]*"
    r"(?:เงินฝาก[ \t]*)?(?:จาก[ \t]*)?ทุกสาขา[ \t]*"
    r"(?:ใน|ของ)[ \t]*สถาบันการเงินเดียวกัน"
)
PAYMENT_ANCHOR = re.compile(r"วันถัดไป|ปีถัดไป")
ID_SCOPE = re.compile(r"(?:หมาย)?เลขบัตร[ \t]*(?:ประชาชน|ปชช\.?)")


def preceding_bound(text: str, position: int) -> str:
    match = BOUND_PREFIX.search(text, max(0, position - 40), position)
    return BOUND_OPERATORS[match["operator"]] if match else ""


def scope_markers(text: str) -> set[tuple[str, ...]]:
    text = unicodedata.normalize("NFKC", text).replace("\u0e4d\u0e32", "\u0e33")
    text = text.translate(THAI_DIGITS)
    # In a per-transaction baht limit, the adjacent daily cap can omit "บาท".
    text = BAHT_DAILY_LIMIT.sub(r"บาท/รายการ สูงสุด \g<value> บาท/วัน", text)
    markers: set[tuple[str, ...]] = set()

    for match in MONEY.finditer(text):
        currency = CURRENCIES[match["currency"]]
        if match["low"]:
            markers.add(("money_range", currency))
            continue
        operator = preceding_bound(text, match.start())
        if not operator:
            following = text[match.end():].lstrip()
            preceding = text[max(0, match.start() - 25):match.start()].rstrip()
            if following.startswith("แรก"):
                operator = "<="
            elif following.startswith("ขึ้นไป") or preceding.endswith("ยอดใช้จ่าย"):
                operator = ">="
        if operator:
            markers.add(("money_bound", currency, operator))

    for match in PERCENT.finditer(text):
        rate = str(parse_amount(match["value"]).normalize())
        markers.add(("percent", preceding_bound(text, match.start()), rate))

    for match in DURATION.finditer(text):
        unit = UNIT_ALIASES.get(match["unit"], match["unit"])
        value = str(parse_amount(match["value"]).normalize())
        operator = preceding_bound(text, match.start())
        preceding = text[max(0, match.start() - 25):match.start()].rstrip()
        if not operator and unit == "รายการ" and preceding.endswith("เมื่อใช้จ่าย"):
            operator = ">="
        markers.add(("duration", operator, value, unit))

    for match in PER_UNIT.finditer(text):
        unit = match["unit"] or match["unit_before_lah"]
        markers.add(("per", UNIT_ALIASES.get(unit, unit)))

    for match in ORDINAL.finditer(text):
        value = str(parse_amount(match["value"]).normalize())
        markers.add(("ordinal", preceding_bound(text, match.start()), value))

    for match in COUNT_WINDOW.finditer(text):
        markers.add(("count_window", match["of"] or match["same"]))

    for match in SCOPE.finditer(text):
        unit = "ผู้ฝาก" if match["unit"] == "รายผู้ฝาก" else match["unit"]
        markers.add(("scope", unit))

    if ONE_DEPOSITOR_SCOPE.search(text):
        markers.add(("scope", "ผู้ฝาก"))
    if SAME_INSTITUTION_SCOPE.search(text):
        markers.add(("scope", "สถาบันการเงิน"))

    markers.update(("payment_anchor", match[0]) for match in PAYMENT_ANCHOR.finditer(text))
    if ID_SCOPE.search(text):
        markers.add(("scope", "เลขบัตรประชาชน"))
    return markers


def scope_group(marker: tuple[str, ...]) -> str:
    kind = marker[0]
    if kind == "money_bound":
        return f"{kind}:{marker[1]}"
    if kind == "scope":
        unit = marker[1]
        return "scope:institution" if unit in ("สถาบันการเงิน", "สาขา") else f"scope:{unit}"
    return kind


def scope_differences(source_text: str, summary_text: str) -> tuple[int, int]:
    source = scope_markers(source_text)
    summary = scope_markers(summary_text)
    removed = Counter(scope_group(marker) for marker in source - summary)
    added = Counter(scope_group(marker) for marker in summary - source)
    return difference_flags(removed, added)


def main() -> None:
    sources = read_csv("sources.csv")
    pairs = read_csv("pairs.csv")
    splits = read_csv("splits.csv")

    source_by_condition = {source["condition_id"]: source for source in sources}
    split_by_doc = {row["doc_id"]: row["split"] for row in splits}

    if len(source_by_condition) != len(sources):
        raise ValueError("Duplicate condition_id in sources.csv")
    if len(split_by_doc) != len(splits):
        raise ValueError("Duplicate doc_id in splits.csv")
    if len({pair["pair_id"] for pair in pairs}) != len(pairs):
        raise ValueError("Duplicate pair_id in pairs.csv")

    joined_pairs = []
    for pair in pairs:
        condition_id = pair["condition_id"]
        source = source_by_condition.get(condition_id)
        if source is None:
            raise ValueError(f"{pair['pair_id']}: no source for {condition_id}")

        doc_id = source["doc_id"]
        split = split_by_doc.get(doc_id)
        if split not in ("train", "dev"):
            raise ValueError(f"{doc_id}: expected a train or dev assignment, got {split!r}")

        joined_pair = {
            **pair,
            "doc_id": doc_id,
            "split": split,
            "source_text": source["source_text"],
        }
        for field in ("source_text", "summary_text", "label"):
            value = joined_pair.get(field)
            if not value or not value.strip():
                raise ValueError(f"{pair['pair_id']}: missing {field}")

        joined_pairs.append(joined_pair)

    train_pairs = [pair for pair in joined_pairs if pair["split"] == "train"]
    dev_pairs = [pair for pair in joined_pairs if pair["split"] == "dev"]

    print("Sources:", len(sources))
    print("Document splits:", len(splits))
    print("Joined pairs:", len(joined_pairs))
    print("Train pairs:", len(train_pairs))
    print("Dev pairs:", len(dev_pairs))
    print(f"Required fields present: {len(joined_pairs)}/{len(pairs)}")

    source_vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
    summary_vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))

    # Learn each vocabulary and its IDF weights from Train.
    train_source = source_vectorizer.fit_transform(
        [pair["source_text"] for pair in train_pairs]
    )
    train_summary = summary_vectorizer.fit_transform(
        [pair["summary_text"] for pair in train_pairs]
    )

    # Reuse the learned vocabularies and weights for Dev.
    dev_source = source_vectorizer.transform(
        [pair["source_text"] for pair in dev_pairs]
    )
    dev_summary = summary_vectorizer.transform(
        [pair["summary_text"] for pair in dev_pairs]
    )

    X_train = csr_matrix(hstack([train_source, train_summary], format="csr"))
    X_dev = csr_matrix(hstack([dev_source, dev_summary], format="csr"))
    y_train = [pair["label"] for pair in train_pairs]
    y_dev = [pair["label"] for pair in dev_pairs]

    # Each detailed feature has a missing column and a replaced/added column.
    train_amount_details = np.array([
        amount_differences(pair["source_text"], pair["summary_text"]) for pair in train_pairs
    ])
    dev_amount_details = np.array([
        amount_differences(pair["source_text"], pair["summary_text"]) for pair in dev_pairs
    ])
    train_scope_details = np.array([
        scope_differences(pair["source_text"], pair["summary_text"]) for pair in train_pairs
    ])
    dev_scope_details = np.array([
        scope_differences(pair["source_text"], pair["summary_text"]) for pair in dev_pairs
    ])

    # Collapse each detailed pair of columns to recover the original A and B.
    train_amounts = csr_matrix(train_amount_details.any(axis=1, keepdims=True))
    dev_amounts = csr_matrix(dev_amount_details.any(axis=1, keepdims=True))
    train_scopes = csr_matrix(train_scope_details.any(axis=1, keepdims=True))
    dev_scopes = csr_matrix(dev_scope_details.any(axis=1, keepdims=True))

    print("A=1 in Train:", train_amounts.nnz)
    print("A=1 in Dev:", dev_amounts.nnz)
    print("B=1 in Train:", train_scopes.nnz)
    print("B=1 in Dev:", dev_scopes.nnz)

    labels = ["ครบ", "ตกหล่น", "เปลี่ยนความหมาย"]
    for name, train_extra, dev_extra in (
        ("baseline", [], []),
        ("TF-IDF + A", [train_amounts], [dev_amounts]),
        ("TF-IDF + B", [train_scopes], [dev_scopes]),
        ("TF-IDF + A+B", [train_amounts, train_scopes], [dev_amounts, dev_scopes]),
        (
            "TF-IDF + A+B (missing/replaced)",
            [csr_matrix(train_amount_details), csr_matrix(train_scope_details)],
            [csr_matrix(dev_amount_details), csr_matrix(dev_scope_details)],
        ),
    ):
        train_features = csr_matrix(hstack([X_train, *train_extra], format="csr"))
        dev_features = csr_matrix(hstack([X_dev, *dev_extra], format="csr"))
        model = LogisticRegression(max_iter=1000)
        model.fit(train_features, y_train)
        dev_predictions = model.predict(dev_features)

        confusion = confusion_matrix(y_dev, dev_predictions, labels=labels)
        class_totals = confusion.sum(axis=1) + confusion.sum(axis=0)
        class_f1 = np.divide(
            2.0 * confusion.diagonal(),
            class_totals,
            out=np.zeros(len(labels), dtype=float),
            where=class_totals != 0,
        )
        wrong_as_complete = sum(
            true_label != "ครบ" and prediction == "ครบ"
            for true_label, prediction in zip(y_dev, dev_predictions, strict=True)
        )

        train_shape = train_features.shape
        if train_shape is None:
            raise ValueError("Training matrix has no shape")
        print(f"{name} | features: {train_shape[1]}")
        print(f"Dev Macro F1 ({name}): {class_f1.mean():.3f}")
        for label, score in zip(labels, class_f1, strict=True):
            print(f"  F1 {label}: {score:.3f}")
        print(f"  Incorrect cases predicted as ครบ: {wrong_as_complete}")


if __name__ == "__main__":
    main()
