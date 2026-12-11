import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from data import RESULTS_DIR


def load_predictions(name):
    """Recharge les prédictions sauvegardées en phase 5."""
    d = np.load(RESULTS_DIR / f"{name}_test_preds.npz")
    return d["y_true"], d["y_pred"], d["probs"]


def load_test_indices():
    """Indices (dans le dataset complet) des images de test, dans l'ordre des prédictions."""
    with open(RESULTS_DIR / "split_indices.json") as f:
        return np.array(json.load(f)["test"])


def top_confusions(y_true, y_pred, classes, n=8):
    """Les n confusions les plus fréquentes (hors diagonale)."""
    cm = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    support = cm.sum(axis=1)
    rows = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i != j and cm[i, j] > 0:
                rows.append({
                    "Vraie classe": classes[i],
                    "Prédite": classes[j],
                    "Nombre": int(cm[i, j]),
                    "% de la classe vraie": round(100 * cm[i, j] / support[i], 1),
                })
    df = pd.DataFrame(rows)
    return df.sort_values("Nombre", ascending=False).head(n).reset_index(drop=True)


def show_errors(base, test_idx, indices, y_true, y_pred, probs, classes, title, ncols=6):
    """Galerie d'images : vraie classe, classe prédite et confiance du modèle."""
    n = len(indices)
    if n == 0:
        print("Aucune image à afficher.")
        return
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.2 * ncols, 2.7 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, i in zip(axes, indices):
        img, _ = base[int(test_idx[i])]
        ax.imshow(img)
        conf = probs[i, y_pred[i]]
        ax.set_title(f"Vrai : {classes[y_true[i]]}\nPréd : {classes[y_pred[i]]} ({conf:.0%})",
                     fontsize=7)
    fig.suptitle(title)
    plt.tight_layout()
    plt.show()