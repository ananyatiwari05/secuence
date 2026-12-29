"""TF-IDF + classical linear baselines for cybersecurity document classification."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


def build_doc_classifier(model_name: str = "logistic_regression", *, seed: int = 42) -> Pipeline:
    """Build a transparent TF-IDF + classical classifier baseline."""
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=2,
        max_features=12_000,
        sublinear_tf=True,
        # Preserve hyphenated CVEs/CWEs/ATT&CK IDs as whole tokens!
        token_pattern=r"(?u)\b[A-Za-z0-9][A-Za-z0-9_.\-]{1,}\b",
    )
    if model_name == "logistic_regression":
        clf = LogisticRegression(max_iter=500, class_weight="balanced", random_state=seed)
    elif model_name == "multinomial_nb":
        clf = MultinomialNB(alpha=0.5)
    else:
        raise ValueError(f"Unsupported doc classifier: {model_name}")
    return Pipeline([("tfidf", vectorizer), ("clf", clf)])


def evaluate_doc_classifiers(
    texts: list[str],
    labels: list[str],
    *,
    test_size: float = 0.25,
    seed: int = 42,
) -> dict[str, object]:
    """Compare TF-IDF + MultinomialNB vs LogisticRegression with stratified holdout."""
    y = np.asarray(labels, dtype=object)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(texts, y))

    X_train = [texts[int(i)] for i in train_idx]
    y_train = y[train_idx]
    X_test = [texts[int(i)] for i in test_idx]
    y_test = y[test_idx]

    classes = sorted(set(labels))
    out: dict[str, object] = {
        "train_count": len(X_train),
        "test_count": len(X_test),
        "classes": classes,
        "models": {},
    }

    for model_name in ("multinomial_nb", "logistic_regression"):
        pipe = build_doc_classifier(model_name, seed=seed)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        report = classification_report(
            y_test,
            preds,
            labels=classes,
            output_dict=True,
            zero_division=0,
        )
        per_class = {
            c: {
                "precision": round(float(report[c]["precision"]), 4),
                "recall": round(float(report[c]["recall"]), 4),
                "f1": round(float(report[c]["f1-score"]), 4),
                "support": int(report[c]["support"]),
            }
            for c in classes
        }
        out["models"][model_name] = {
            "macro_f1": round(float(f1_score(y_test, preds, average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(y_test, preds, average="weighted", zero_division=0)), 4),
            "per_class": per_class,
            "confusion_matrix": confusion_matrix(y_test, preds, labels=classes).tolist(),
        }
    return out
