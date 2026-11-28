# Cats vs Dogs — Custom CNN (from Scratch)

Binary cat/dog image classification on the Oxford-IIIT Pet dataset, trained **without
pretrained weights**. The notebook documents the full progression from a small baseline CNN
to a custom residual network with balanced data and offline augmentation.

## Result

| Metric | Value |
|---|---|
| Test accuracy | **87.74%** |
| Validation accuracy | 99.01% |
| Baseline CNN (Phase 1) | 67.30% train / 67.78% validation |

## Contents

| Path | Description |
|---|---|
| `notebooks/230201318_Cat_vs_Dog.ipynb` | Full experiment notebook (baseline CNN, batch-norm/dropout variant, balancing, scratch ResNet) |
| `reports/Project Report_ Image Classification (Cats vs Dogs).md` | Project report with figures and analysis |

## Approach

1. **Baseline CNN** — 3 conv layers (32/64/128), global average pooling, dense 128, sigmoid.
2. **Regularised CNN** — added batch normalisation after every convolution and 40% dropout,
   plus contrast augmentation.
3. **Balanced dataset** — the raw split was about 4,900 dogs vs 2,400 cats, which produced a
   "dog bias" at ~67% accuracy. The data was capped at 2,376 images per class (4,752 total)
   and expanded to 18,968 images with static augmentation on Google Drive.
4. **Scratch ResNet** — residual blocks with a deeper classifier head, reaching 87.74% test
   accuracy.

## Running

The notebook was written for Google Colab (`google.colab.drive` is imported) and mounts data
from Google Drive. To run it elsewhere, replace the `drive.mount(...)` cell and point
`BASE_DIR` at a local copy of the prepared dataset. GPU is strongly recommended: the report
records about 560-600 s per epoch on the hardware used.

## Notes

* The report contains the original analysis and inline figures.
* This is the first experiment in a five-part project; the others (transfer learning on the
  same binary task, cat breeds, dog breeds, segmentation) live in separate repositories.
