# EuroSAT Land Cover Classification: CNN vs ResNet18

Deep learning project on satellite image classification (Sentinel-2, 10 land-use classes).
A custom CNN is compared with ResNet18 trained from scratch and with ImageNet-pretrained ResNet18.

## Research question
Does transfer learning improve land-cover classification compared with a CNN trained
from scratch, under the same data and evaluation conditions?

## Dataset
EuroSAT (RGB): 27,000 images of 64×64 pixels, 10 classes. Stratified split 70/15/15
(seed 42, indices saved in `results/split_indices.json`, same split for every model).

## Method
- **BaselineCNN**: 3 blocks (Conv-BatchNorm-ReLU-MaxPool), global average pooling, 94,986 parameters.
- **ResNet18 from scratch** and **ResNet18 pretrained** (whole network fine-tuned, ~11.2M parameters).
- Same augmentation (flips, 90° rotations, light colour jitter), optimizer (Adam), epochs (12) and
  scheduler (ReduceLROnPlateau). Learning rate: 1e-3 (CNN, ResNet scratch), 1e-4 (ResNet pretrained).
- Model selection on the validation set; the test set was evaluated once.

## Results (test set, 4,050 images)
| Model | Test accuracy | 95% CI (±) | Macro F1 | Errors / 4,050 | Best val acc | Selected epoch |
|---|---|---|---|---|---|---|
| BaselineCNN | 0.8953 | 0.0094 | 0.8927 | 424 | 0.8980 | 10 |
| ResNet18 (scratch) | 0.9286 | 0.0079 | 0.9269 | 289 | 0.9257 | 11 |
| ResNet18 (pretrained) | 0.9780 | 0.0045 | 0.9774 | 89 | 0.9763 | 12 |

The 95% confidence interval only reflects test-set sampling; it does not capture variability between training runs.

![Validation curves](results/curves_comparison.png)

Key findings:
- The pretrained ResNet18 makes 89 errors, against 424 for the baseline CNN (-79%).
- The ResNet18 trained from scratch lies in between (about 289 errors) but its validation curve was
  unstable and had not converged after 12 epochs.
- Test accuracy is consistent with the best validation accuracy for all three models.

## Error analysis
- Three families of confusions: **crops** (AnnualCrop / PermanentCrop / HerbaceousVegetation / Pasture),
  **linear structures** (River / Highway) and **built-up areas** (Industrial / Residential).
  The crop confusions are the most persistent: even the pretrained model still confuses
  AnnualCrop and PermanentCrop (19 images in one direction, 6 in the other).
- Confusions are asymmetric (e.g. the baseline sends 13% of PermanentCrop to HerbaceousVegetation,
  but only 3% in the opposite direction).
- 31 test images are misclassified by all three models; several contain mixed land uses or
  ambiguous content.
- The pretrained model is more confident when right (0.99 vs 0.90 for the baseline) and its remaining
  errors are more often high-confidence ones (20 of 89 above 90% confidence).

![Confusion matrix](results/confusion_resnet18_pretrained.png)

## Interpretability (Grad-CAM)
Grad-CAM maps follow structures for the baseline (roads, river channel, roofs) but are coarse for
ResNet18 on 64×64 inputs (4×4 and 2×2 feature maps). A random-weights control showed that maps from
`layer3` partly reflect generic image structure, so they are read as trends, not as precise localisation.

![Grad-CAM](results/gradcam_correct.png)

## Limitations
- One run per model (single seed): differences below about one point should not be over-interpreted.
- 12 epochs only; ResNet18 from scratch was unstable and had not converged.
- No systematic hyperparameter search; trained on CPU.
- Grad-CAM resolution is limited by the 64×64 input.

## Reproduce
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
Run the notebooks in `notebooks/` in order (01 → 08). The dataset is downloaded automatically.

Notebooks 03 and 04 train the models (this takes a while on CPU). Model weights are not versioned (`*.pth` is in `.gitignore`).

## Repository structure
`src/` reusable code (data, models, training, evaluation, error analysis, Grad-CAM) ·
`notebooks/` one notebook per phase · `results/` metrics, figures, predictions

## References
Helber et al., *EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover
Classification*, IEEE JSTARS, 2019. · Selvaraju et al., *Grad-CAM*, ICCV 2017. · He et al., *Deep Residual Learning*, CVPR 2016.