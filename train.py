import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Ensure Matplotlib uses a writable cache directory and a headless backend
_mpl_dir = os.environ.get("MPLCONFIGDIR")
if not _mpl_dir:
    _mpl_dir = os.path.join(os.getcwd(), ".mplconfig")
    try:
        os.makedirs(_mpl_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = _mpl_dir
    except Exception:
        # If creation fails, let Matplotlib fall back to a temp cache
        pass
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt


from preprocess import clean_text


def load_dataset(path: str | None) -> pd.DataFrame:
    if path and os.path.exists(path):
        df = pd.read_csv(path)
    else:
        # Fallback: generate data on the fly
        from data_generator import generate_transactions

        df = generate_transactions(n=1000, random_state=42)
    # Ensure required columns exist
    expected = {"date", "amount", "description", "category"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing columns: {missing}")
    return df


def build_pipeline() -> Pipeline:
    text_vectorizer = TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2), min_df=1)
    preprocessor = ColumnTransformer(
        transformers=[
            ("text", text_vectorizer, "description"),
            ("amount", StandardScaler(with_mean=False), ["amount"]),
        ]
    )
    clf = LogisticRegression(max_iter=1000)
    pipe = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("clf", clf),
        ]
    )
    return pipe


def plot_confusion_matrix(cm: np.ndarray, labels: list[str], out_path: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="True label",
        xlabel="Predicted label",
        title="Confusion Matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center", color="white" if cm[i, j] > thresh else "black")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train a payments categorization model.")
    parser.add_argument("--input", type=str, default="sample_transactions.csv", help="Path to CSV dataset (optional)")
    parser.add_argument("--model_out", type=str, default="model.pkl", help="Model output path")
    parser.add_argument("--metrics_out", type=str, default="metrics.json", help="Metrics JSON output path")
    parser.add_argument(
        "--confusion_out", type=str, default="confusion_matrix.png", help="Confusion matrix image output path"
    )
    args = parser.parse_args()

    df = load_dataset(args.input)
    X = df[["description", "amount"]].copy()
    y = df["category"].astype(str)

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    except ValueError:
        # Fallback for tiny datasets or classes with <2 samples
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=None
        )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="weighted")
    labels = sorted(y.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    # Save artifacts
    joblib.dump(pipeline, args.model_out)
    plot_confusion_matrix(cm, labels, args.confusion_out)

    metrics = {
        "accuracy": acc,
        "f1_weighted": f1,
        "labels": labels,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "model_path": str(Path(args.model_out).resolve()),
        "confusion_matrix_path": str(Path(args.confusion_out).resolve()),
    }
    with open(args.metrics_out, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))
    print(f"Saved model to {args.model_out}")
    print(f"Saved metrics to {args.metrics_out}")
    print(f"Saved confusion matrix plot to {args.confusion_out}")


if __name__ == "__main__":
    main()
