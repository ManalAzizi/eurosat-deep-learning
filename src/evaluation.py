import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from data import RESULTS_DIR


def load_weights(model, name, device):
    """Charge les meilleurs poids sauvegardés pendant l'entraînement."""
    path = RESULTS_DIR / f"{name}.pth"
    model.load_state_dict(torch.load(path, map_location=device))
    return model


@torch.no_grad()
def predict(model, loader, device):
    """Retourne (y_true, y_pred, probs) sur tout le loader."""
    model.eval()
    model.to(device)
    all_true, all_probs = [], []
    for images, labels in loader:
        probs = torch.softmax(model(images.to(device)), dim=1).cpu()
        all_probs.append(probs)
        all_true.append(labels)
    probs = torch.cat(all_probs).numpy()
    y_true = torch.cat(all_true).numpy()
    return y_true, probs.argmax(axis=1), probs


def summarize(y_true, y_pred):
    """Métriques globales sur le jeu de test."""
    acc = accuracy_score(y_true, y_pred)
    p_m, r_m, f_m, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    _, _, f_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0)
    ci = 1.96 * np.sqrt(acc * (1 - acc) / len(y_true))  # intervalle de confiance 95 %
    return {
        "Accuracy": acc,
        "IC 95% (±)": ci,
        "Precision (macro)": p_m,
        "Recall (macro)": r_m,
        "F1 (macro)": f_m,
        "F1 (pondéré)": f_w,
    }


def save_predictions(name, y_true, y_pred, probs):
    """Sauvegarde les prédictions pour la phase 6 (matrice de confusion, erreurs, Grad-CAM)."""
    np.savez(RESULTS_DIR / f"{name}_test_preds.npz",
             y_true=y_true, y_pred=y_pred, probs=probs)