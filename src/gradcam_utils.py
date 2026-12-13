import json

import numpy as np
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from data import STATS_FILE, get_transforms
from data_transfer import IMAGENET_MEAN, IMAGENET_STD


def get_eval_transform(kind):
    """Transformation d'évaluation : 'cnn' (stats EuroSAT) ou 'resnet' (stats ImageNet)."""
    if kind == "cnn":
        with open(STATS_FILE) as f:
            s = json.load(f)
        mean, std = s["mean"], s["std"]
    else:
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    return get_transforms(mean, std, augment=False)


def make_cam(model, target_layer):
    """Crée l'objet Grad-CAM pour un modèle (CPU suffit pour quelques dizaines d'images)."""
    model.eval()
    return GradCAM(model=model, target_layers=[target_layer])


def explain(cam, pil_img, transform, class_idx):
    """Retourne (carte brute, image avec la carte superposée) pour la classe class_idx."""
    x = transform(pil_img).unsqueeze(0)
    heat = cam(input_tensor=x, targets=[ClassifierOutputTarget(int(class_idx))])[0]
    rgb = np.array(pil_img).astype(np.float32) / 255.0   # image brute dans [0, 1]
    overlay = show_cam_on_image(rgb, heat, use_rgb=True)
    return heat, overlay