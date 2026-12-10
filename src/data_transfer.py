import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import EuroSAT

from data import SEED, DATA_ROOT, set_seed, make_split, get_transforms, TransformedSubset

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _with_resize(transform, image_size):
    """Ajoute un redimensionnement en tête de la transformation, si demandé."""
    if image_size is None:
        return transform
    return transforms.Compose([transforms.Resize(image_size), transform])


def get_resnet_dataloaders(batch_size=64, num_workers=0, augment=True, image_size=None):
    """DataLoaders pour ResNet18 : même split que le CNN, normalisation ImageNet."""
    set_seed()
    base = EuroSAT(root=str(DATA_ROOT), download=False)
    targets = [label for _, label in base.samples]

    # Même fichier de split que pour le CNN : exactement les mêmes images
    train_idx, val_idx, test_idx = make_split(targets)

    t_train = _with_resize(get_transforms(IMAGENET_MEAN, IMAGENET_STD, augment), image_size)
    t_eval = _with_resize(get_transforms(IMAGENET_MEAN, IMAGENET_STD, False), image_size)

    train_ds = TransformedSubset(base, train_idx, t_train)
    val_ds = TransformedSubset(base, val_idx, t_eval)
    test_ds = TransformedSubset(base, test_idx, t_eval)

    g = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, generator=g)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers)
    return train_loader, val_loader, test_loader, base.classes