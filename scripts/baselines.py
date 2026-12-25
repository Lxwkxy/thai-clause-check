"""Extra Dev-only baselines. Fits on Train; never reads the Test files."""

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score

from run_2x2 import amount_differences, read_csv, scope_differences

LABELS = ["ครบ", "ตกหล่น", "เปลี่ยนความหมาย"]


def main():
    sources = {r["condition_id"]: r for r in read_csv("sources.csv")}
    splits = {r["doc_id"]: r["split"] for r in read_csv("splits.csv")}
    rows = {"train": [], "dev": []}
    for pair in read_csv("pairs.csv"):
        source = sources[pair["condition_id"]]
        rows[splits[source["doc_id"]]].append({**pair, "source_text": source["source_text"]})
    y = {split: [r["label"] for r in part] for split, part in rows.items()}

    rules = {
        split: np.array([
            [*amount_differences(r["source_text"], r["summary_text"]),
             *scope_differences(r["source_text"], r["summary_text"])]
            for r in part
        ])
        for split, part in rows.items()
    }
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
    summary = {"train": vectorizer.fit_transform([r["summary_text"] for r in rows["train"]])}
    summary["dev"] = vectorizer.transform([r["summary_text"] for r in rows["dev"]])

    for name, model, x in (
        ("Dummy (most frequent)", DummyClassifier(strategy="most_frequent"), rules),
        ("Summary text only", LogisticRegression(max_iter=1000), summary),
        ("Rule features only", LogisticRegression(max_iter=1000), rules),
    ):
        predicted = model.fit(x["train"], y["train"]).predict(x["dev"])
        score = f1_score(y["dev"], predicted, labels=LABELS, average="macro", zero_division=0)
        print(f"{name} | Dev Macro F1: {score:.3f}")
        print(confusion_matrix(y["dev"], predicted, labels=LABELS))


if __name__ == "__main__":
    main()
