"""Freeze the selected 2x2 variants, then evaluate the locked Test separately."""

import argparse
import json
from collections import Counter
from pathlib import Path
from runpy import run_path
from shutil import copyfile
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import sklearn
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from train_freeze_v2 import LABELS, ROOT, check_disjoint, check_hashes, digest, join_pairs, read_csv

DATA = ROOT / "data/2x2"
FROZEN = ROOT / "artifacts/2x2-frozen-v1"
RULES = ROOT / "scripts/run_2x2.py"
RUNNER = Path(__file__).resolve()
DEVELOPMENT_FILES = ("sources.csv", "pairs.csv", "splits.csv")
TEXT_FIELDS = ("source_text", "summary_text")
VARIANTS = ("baseline", "A+B original", "A+B missing/replaced")


def feature_matrices(rows, vectorizers, rules):
    text_blocks = [
        vectorizer.transform([row[field] for row in rows])
        for field, vectorizer in zip(TEXT_FIELDS, vectorizers, strict=True)
    ]
    text = csr_matrix(hstack(text_blocks, format="csr"))
    details = [
        np.array([rules[feature](row["source_text"], row["summary_text"]) for row in rows])
        for feature in ("amount_differences", "scope_differences")
    ]
    flags = [csr_matrix(detail.any(axis=1, keepdims=True)) for detail in details]
    return {
        "baseline": text,
        "A+B original": csr_matrix(hstack([text, *flags], format="csr")),
        "A+B missing/replaced": csr_matrix(
            hstack([text, *(csr_matrix(detail) for detail in details)], format="csr")
        ),
    }


def freeze():
    if FROZEN.exists():
        raise FileExistsError(f"Frozen bundle already exists: {FROZEN}")

    input_hashes = {
        str((DATA / name).relative_to(ROOT).as_posix()): digest(DATA / name)
        for name in DEVELOPMENT_FILES
    }
    sources = read_csv(DATA / "sources.csv")
    rows = join_pairs(sources, read_csv(DATA / "pairs.csv"))
    splits = read_csv(DATA / "splits.csv")
    split_by_doc = {row["doc_id"]: row["split"] for row in splits}
    if len(split_by_doc) != len(splits) or set(split_by_doc) != {row["doc_id"] for row in sources}:
        raise ValueError("Expected one split per development document")
    train = [row for row in rows if split_by_doc[row["doc_id"]] == "train"]
    dev = [row for row in rows if split_by_doc[row["doc_id"]] == "dev"]
    if (len(train), len(dev), len(rows)) != (39, 15, 54):
        raise ValueError("Expected the original 39 Train and 15 Dev pairs")

    with TemporaryDirectory(dir=FROZEN.parent) as temporary:
        stage = Path(temporary) / "bundle"
        stage.mkdir()
        copyfile(RULES, stage / "feature_rules.py")
        rules = run_path(str(stage / "feature_rules.py"))
        vectorizers = tuple(
            TfidfVectorizer(analyzer="char", ngram_range=(2, 4)).fit([row[field] for row in train])
            for field in TEXT_FIELDS
        )
        train_features = feature_matrices(train, vectorizers, rules)
        dev_features = feature_matrices(dev, vectorizers, rules)
        train_labels = [row["label"] for row in train]
        dev_labels = [row["label"] for row in dev]
        models = {
            name: LogisticRegression(max_iter=1000).fit(train_features[name], train_labels)
            for name in VARIANTS
        }
        dev_scores = {
            name: float(f1_score(
                dev_labels, model.predict(dev_features[name]),
                labels=LABELS, average="macro", zero_division=0,
            ))
            for name, model in models.items()
        }
        if tuple(round(dev_scores[name], 3) for name in VARIANTS) != (0.232, 0.600, 1.000):
            raise ValueError(f"Frozen variants did not reproduce the previous Dev scores: {dev_scores}")

        joblib.dump({"vectorizers": vectorizers, "models": models}, stage / "models.joblib")
        manifest = {
            "version": FROZEN.name,
            "sklearn_version": sklearn.__version__,
            "train_pairs": len(train),
            "dev_pairs": len(dev),
            "train_doc_ids": sorted({row["doc_id"] for row in train}),
            "dev_doc_ids": sorted({row["doc_id"] for row in dev}),
            "variants": list(VARIANTS),
            "dev_macro_f1": dev_scores,
            "input_sha256": input_hashes,
            "runner_sha256": digest(RUNNER),
            "artifact_sha256": {
                name: digest(stage / name) for name in ("feature_rules.py", "models.joblib")
            },
        }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        check_hashes(ROOT, input_hashes)
        check_hashes(stage, manifest["artifact_sha256"])
        stage.rename(FROZEN)

    print(f"Frozen bundle: {FROZEN.relative_to(ROOT).as_posix()}")
    print(f"Train: {len(train)} pairs; Dev: {len(dev)} pairs")
    for name, score in dev_scores.items():
        print(f"{name} Dev Macro F1: {score:.3f}")


def evaluate():
    manifest = json.loads((FROZEN / "manifest.json").read_text(encoding="utf-8"))
    if manifest["runner_sha256"] != digest(RUNNER):
        raise ValueError("Evaluation runner differs from the frozen version")
    if manifest["sklearn_version"] != sklearn.__version__:
        raise ValueError("scikit-learn version differs from the frozen version")
    check_hashes(FROZEN, manifest["artifact_sha256"])
    check_hashes(ROOT, manifest["input_sha256"])

    test = DATA / "test"
    lock = json.loads((test / "manifest.json").read_text(encoding="utf-8"))
    if lock["split"] != "test" or set(lock["input_sha256"]) != {"sources.csv", "pairs.csv"}:
        raise ValueError("Invalid Test lock manifest")
    check_hashes(test, lock["input_sha256"])
    sources = read_csv(test / "sources.csv")
    examples = join_pairs(sources, read_csv(test / "pairs.csv"))
    check_disjoint(sources, read_csv(DATA / "sources.csv"))
    labels_by_document = {
        source["doc_id"]: dict(Counter(
            row["label"] for row in examples if row["doc_id"] == source["doc_id"]
        ))
        for source in sources
    }
    if (len(sources), len(examples)) != (3, 9) or labels_by_document != lock["labels_by_document"]:
        raise ValueError("Test rows differ from the locked document and label counts")

    bundle = joblib.load(FROZEN / "models.joblib")
    rules = run_path(str(FROZEN / "feature_rules.py"))
    matrices = feature_matrices(examples, bundle["vectorizers"], rules)
    actual = [row["label"] for row in examples]
    print(f"Verified Test lock: {len(sources)} documents, {len(examples)} pairs")
    for name in manifest["variants"]:
        predicted = bundle["models"][name].predict(matrices[name])
        scores = f1_score(actual, predicted, labels=LABELS, average=None, zero_division=0)
        errors = [
            (row["pair_id"], row["label"], prediction)
            for row, prediction in zip(examples, predicted, strict=True)
            if row["label"] != prediction
        ]
        print(f"{name} | Macro F1: {scores.mean():.3f} | correct: {len(examples) - len(errors)}/{len(examples)}")
        for label, score in zip(LABELS, scores, strict=True):
            print(f"  F1 {label}: {score:.3f}")
        print(f"  Incorrect cases predicted as ครบ: {sum(prediction == 'ครบ' for _, _, prediction in errors)}")
        for pair_id, label, prediction in errors:
            print(f"  {pair_id} | เฉลย: {label} | ทาย: {prediction}")

    check_hashes(test, lock["input_sha256"])
    check_hashes(FROZEN, manifest["artifact_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "evaluate"))
    if parser.parse_args().action == "freeze":
        freeze()
    else:
        evaluate()
