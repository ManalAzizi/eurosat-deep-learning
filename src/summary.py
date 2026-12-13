import json

import numpy as np
import pandas as pd

from data import RESULTS_DIR
from error_analysis import load_predictions
from evaluation import summarize

RUNS = {
    "BaselineCNN": "baseline_cnn",
    "ResNet18 scratch": "resnet18_scratch",
    "ResNet18 pré-entraîné": "resnet18_pretrained",
}


def build_summary():
    rows = []
    for label, name in RUNS.items():
        y_true, y_pred, _ = load_predictions(name)
        with open(RESULTS_DIR / f"{name}_history.json") as f:
            h = json.load(f)
        s = summarize(y_true, y_pred)
        rows.append({
            "Modèle": label,
            "Accuracy test": s["Accuracy"],
            "IC 95% (±)": s["IC 95% (±)"],
            "F1 macro": s["F1 (macro)"],
            "Erreurs / 4050": int((y_true != y_pred).sum()),
            "Meilleure val acc": max(h["val_acc"]),
            "Époque retenue": int(np.argmax(h["val_acc"])) + 1,
        })
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "summary.csv", index=False)
    return df


def to_markdown(df, floatfmt=".4f"):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        cells = [f"{v:{floatfmt}}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)