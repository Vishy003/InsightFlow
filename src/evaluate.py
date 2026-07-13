from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("results") / ".mpl-cache"))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

try:
    from .train import CATEGORICAL_FEATURES, NUMERIC_FEATURES
    from .utils import ensure_dir, load_csv, save_json
except ImportError:  # pragma: no cover
    from train import CATEGORICAL_FEATURES, NUMERIC_FEATURES
    from utils import ensure_dir, load_csv, save_json


def plot_confusion(y_true, y_pred, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(
        confusion_matrix=confusion_matrix(y_true, y_pred),
        display_labels=["Class 0", "Class 1"],
    ).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title("InsightFlow Holdout Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def evaluate_model(models_dir: str | Path, results_dir: str | Path) -> dict:
    models_dir = Path(models_dir)
    results_dir = ensure_dir(results_dir)
    model = joblib.load(models_dir / "classifier.joblib")
    data = load_csv(models_dir / "holdout_features.csv")
    X = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = data["label"]
    y_pred = model.predict(X)
    y_prob = model.predict_proba(X)[:, 1]

    metrics = {
        "accuracy": round(float(accuracy_score(y, y_pred)), 4),
        "precision": round(float(precision_score(y, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, y_prob)), 4),
        "evaluation_rows": int(len(y)),
    }
    save_json(metrics, results_dir / "metrics.json")
    (results_dir / "classification_report.txt").write_text(
        classification_report(y, y_pred, zero_division=0), encoding="utf-8"
    )
    plot_confusion(y, y_pred, results_dir / "confusion_matrix.png")
    pd.DataFrame({"y_true": y, "y_pred": y_pred, "y_prob": y_prob}).to_csv(
        results_dir / "prediction_preview.csv", index=False
    )
    return metrics


def main() -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description="Evaluate the holdout dataset.")
    parser.add_argument("--models_dir", default="models")
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()
    metrics = evaluate_model(args.models_dir, args.results_dir)
    print(metrics)
    print(f"Results saved to: {args.results_dir}")


if __name__ == "__main__":
    main()  # pragma: no cover
