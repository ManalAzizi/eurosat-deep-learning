import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import EuroSAT
#6 grandes opérations :

#Charger le dataset EuroSAT.
SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
SPLIT_FILE = RESULTS_DIR / "split_indices.json"
STATS_FILE = RESULTS_DIR / "norm_stats.json"


def set_seed(seed=SEED):
    """Fixe toutes les graines aléatoires pour la reproductibilité."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

#Diviser les images en trois ensembles : Train, Validation et Test.
def make_split(targets, val_size=0.15, test_size=0.15, seed=SEED):
    """Split stratifié train/val/test, sauvegardé dans un fichier JSON."""
    RESULTS_DIR.mkdir(exist_ok=True)
    if SPLIT_FILE.exists():
        with open(SPLIT_FILE) as f:
            s = json.load(f)
        return np.array(s["train"]), np.array(s["val"]), np.array(s["test"])

    targets = np.array(targets)
    indices = np.arange(len(targets))

    train_idx, temp_idx = train_test_split(
        indices, test_size=val_size + test_size,
        stratify=targets, random_state=seed,
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=test_size / (val_size + test_size),
        stratify=targets[temp_idx], random_state=seed,
    )

    with open(SPLIT_FILE, "w") as f:
        json.dump({"train": train_idx.tolist(),
                   "val": val_idx.tolist(),
                   "test": test_idx.tolist()}, f)
    return train_idx, val_idx, test_idx

#Calculer la moyenne et l'écart-type des images d'entraînement.
def compute_mean_std(dataset, indices):
    """Moyenne et écart-type par canal, calculés sur le TRAIN uniquement."""
    if STATS_FILE.exists():
        with open(STATS_FILE) as f:
            s = json.load(f)
        return s["mean"], s["std"]

    to_tensor = transforms.ToTensor()
    s1 = torch.zeros(3)
    s2 = torch.zeros(3)
    n_pixels = 0
    for i in indices:
        img, _ = dataset[int(i)]
        x = to_tensor(img)
        s1 += x.sum(dim=(1, 2))
        s2 += (x ** 2).sum(dim=(1, 2))
        n_pixels += x.shape[1] * x.shape[2]

    mean = s1 / n_pixels
    std = (s2 / n_pixels - mean ** 2).sqrt()
    with open(STATS_FILE, "w") as f:
        json.dump({"mean": mean.tolist(), "std": std.tolist()}, f)
    return mean.tolist(), std.tolist()

#Appliquer des transformations et normaliser les images.
def get_transforms(mean, std, augment):
    """Transformations d'entraînement (avec augmentation) ou d'évaluation."""
    normalize = transforms.Normalize(mean, std)
    if augment:
        return transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomChoice(
                [transforms.RandomRotation((a, a)) for a in (0, 90, 180, 270)]
            ),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            normalize,
        ])
    return transforms.Compose([transforms.ToTensor(), normalize])

#Créer des sous-ensembles adaptés à PyTorch.
class TransformedSubset(Dataset):
    """Sous-ensemble du dataset avec sa propre transformation."""

    def __init__(self, base, indices, transform):
        self.base = base
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        img, label = self.base[int(self.indices[i])]
        return self.transform(img), label

#Utiliser des DataLoader pour fournir les images au modèle par lots (batches).
def get_dataloaders(batch_size=64, num_workers=0, augment=True):
    """Retourne train_loader, val_loader, test_loader et la liste des classes."""
    set_seed()
    base = EuroSAT(root=str(DATA_ROOT), download=False)
    targets = [label for _, label in base.samples]

    train_idx, val_idx, test_idx = make_split(targets)
    mean, std = compute_mean_std(base, train_idx)

    train_ds = TransformedSubset(base, train_idx, get_transforms(mean, std, augment))
    val_ds = TransformedSubset(base, val_idx, get_transforms(mean, std, False))
    test_ds = TransformedSubset(base, test_idx, get_transforms(mean, std, False))

    g = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers)
    return train_loader, val_loader, test_loader, base.classes


if __name__ == "__main__":
    train_loader, val_loader, test_loader, classes = get_dataloaders()
    print("Train / Val / Test :",
          len(train_loader.dataset), "/",
          len(val_loader.dataset), "/",
          len(test_loader.dataset))

    images, labels = next(iter(train_loader))
    print("Forme d'un batch d'images :", images.shape)
    print("Forme d'un batch d'étiquettes :", labels.shape)
    print("Valeurs min / max :", images.min().item(), "/", images.max().item())
    #