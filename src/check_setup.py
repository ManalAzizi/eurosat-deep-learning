import torch
import torchvision
from torchvision.datasets import EuroSAT

print("PyTorch :", torch.__version__)
print("Torchvision :", torchvision.__version__)
print("GPU CUDA disponible :", torch.cuda.is_available())

dataset = EuroSAT(root="data", download=True)
print("Nombre d'images :", len(dataset))
print("Classes :", dataset.classes)

image, label = dataset[0]
print("Taille d'une image :", image.size)
print("Classe de la première image :", dataset.classes[label])