"""Train and freeze the fee payer model using the original Train and new Train only."""
import csv
import hashlib
import json
from pathlib import Path
from runpy import run_path
from shutil import copyfile
from tempfile import TemporaryDirectory

import joblib
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "artifacts/frozen-v1"
V2 = ROOT / "artifacts/frozen-v2"
DATA = ROOT / "data"
LABELS = ["ครบ", "ตกหล่น", "เปลี่ยนความหมาย"]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file, strict=True))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_hashes(base, expected):
    for filename, value in expected.items():
        if digest(base / filename) != value:
            raise ValueError(f"Hash mismatch for {base / filename}")


def check_disjoint(left, right):
    for key in ("doc_id", "condition_id", "source_ref"):
        values = lambda rows: {row[key].split("#", 1)[0].casefold() for row in rows}
        if overlap := values(left) & values(right):
            raise ValueError(f"Overlapping {key}: {sorted(overlap)}")


def join_pairs(sources, pairs):
    by_id = {row["condition_id"]: row for row in sources}
    if len(by_id) != len(sources) or len({row["pair_id"] for row in pairs}) != len(pairs):
        raise ValueError("Duplicate IDs")
    joined = []
    for pair in pairs:
        if pair["label"] not in LABELS:
            raise ValueError(f"Invalid label in {pair['pair_id']}")
        joined.append({**by_id[pair["condition_id"]], **pair})
    return joined


def main():
    if V2.exists():
        raise FileExistsError(f"Frozen directory already exists: {V2}")
    first = json.loads((V1 / "manifest.json").read_text(encoding="utf-8"))
    check_hashes(V1, first["artifact_sha256"])
    check_hashes(ROOT, first["input_sha256"])
    original = read_csv(DATA / "sources.csv")
    extra = read_csv(DATA / "v2/train/sources.csv")
    check_disjoint(extra, original + read_csv(DATA / "test/sources.csv"))
    splits = {row["doc_id"]: row["split"] for row in read_csv(DATA / "splits.csv")}
    old_pairs = join_pairs(original, read_csv(DATA / "pairs.csv"))
    added = join_pairs(extra, read_csv(DATA / "v2/train/pairs.csv"))
    train = [row for row in old_pairs if splits[row["doc_id"]] == "train"] + added
    dev = [row for row in old_pairs if splits[row["doc_id"]] == "dev"]
    previous = joblib.load(V1 / "model.joblib")
    bundle = {
        "source_vectorizer": clone(previous["source_vectorizer"]).fit([row["source_text"] for row in train]),
        "summary_vectorizer": clone(previous["summary_vectorizer"]).fit([row["summary_text"] for row in train]),
        "payer_feature_scale": 2,
    }
    inputs = [
        "data/sources.csv", "data/pairs.csv", "data/splits.csv",
        "data/v2/train/sources.csv", "data/v2/train/pairs.csv",
        "scripts/train_freeze_v2.py", "scripts/fee_payer_rules.py",
    ]
    with TemporaryDirectory(dir=V2.parent) as stage:
        folder = Path(stage) / "bundle"
        folder.mkdir()
        copyfile(V1 / "feature_rules.py", folder / "base_rules.py")
        copyfile(ROOT / "scripts/fee_payer_rules.py", folder / "feature_rules.py")
        rules = run_path(str(folder / "feature_rules.py"))
        expected = {"ครบ": (0, 0), "ตกหล่น": (1, 0), "เปลี่ยนความหมาย": (0, 1)}
        for row in added:
            observed = rules["payer_features"](row)
            if observed != expected[row["label"]]:
                raise ValueError(f"{row['pair_id']} has unexpected payer features: {observed}")
        transform = rules["transform_pairs"]
        bundle["model"] = LogisticRegression(max_iter=1000).fit(
            transform(train, bundle), [row["label"] for row in train]
        )
        dev_score = f1_score(
            [row["label"] for row in dev], bundle["model"].predict(transform(dev, bundle)),
            labels=LABELS, average="macro", zero_division=0,
        )
        joblib.dump(bundle, folder / "model.joblib")
        manifest = {
            "version": "frozen-v2",
            "train_pairs": len(train),
            "dev_pairs": len(dev),
            "dev_macro_f1": dev_score,
            "train_doc_ids": sorted({row["doc_id"] for row in train}),
            "dev_doc_ids": sorted({row["doc_id"] for row in dev}),
            "payer_feature_scale": bundle["payer_feature_scale"],
            "new_features": ["payer_omitted", "payer_changed"],
            "input_sha256": {name: digest(ROOT / name) for name in inputs},
            "artifact_sha256": {
                name: digest(folder / name) for name in ("base_rules.py", "feature_rules.py", "model.joblib")
            },
        }
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        folder.rename(V2)
    print(f"Frozen v2 | Train: {len(train)} pairs | Dev: {len(dev)} pairs | Dev Macro F1: {dev_score:.3f}")


if __name__ == "__main__":
    main()
