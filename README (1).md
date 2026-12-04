# TransGraph U-Net for Multi-Modal Segmentation

**Accepted at ICICT.**
Jashwanth Alasyam, Bhuvan Tanneru, Muhammad Khan, Belinda Copus · University of Central Missouri

TransGraph U-Net is a 2D U-Net whose bottleneck runs GraphSAGE message passing on the feature-token grid and then transformer self-attention: local layout first, then global context. To isolate the effect of the bottleneck, we train three variants that share the same encoder, decoder, loss, data split and training schedule, and differ only in the bottleneck:

| Variant | Bottleneck |
|---|---|
| Transformer (TransUNet-style) | 4 transformer layers, multi-head self-attention |
| Graph U-Net | 4 GraphSAGE layers on a 4-connected token grid |
| **Hybrid (TransGraph U-Net)** | 4 GraphSAGE layers, then 4 transformer layers |

All three are evaluated on seven public datasets across five imaging domains: cardiac MRI, retinal OCT, fundus photography, chest X-ray and panoramic dental X-ray.

![TransGraph U-Net framework](assets/architecture.png)

## Results

Held-out test Dice (%). Best variant per dataset in bold.

| Variant | ACDC | MS-CMRSeg | OCT | DRISHTI-GS | DRIVE | Chest X-ray | Dental |
|---|---|---|---|---|---|---|---|
| Transformer | 89.20 | **87.99** | 89.12 | 84.87 | **78.30** | 96.62 | 90.01 |
| Graph U-Net | 88.67 | 87.41 | 89.17 | 82.82 | 76.71 | 96.57 | 90.01 |
| Hybrid (proposed) | **89.99** | 87.85 | **89.95** | **85.04** | 77.74 | **96.71** | **90.11** |

The hybrid gives the best Dice on 5 of 7 datasets and beats the graph-only variant on all 7. Its margin over the transformer variant is under one Dice point on every dataset, and each setting was trained once, so small differences should not be read as statistically significant.

Compared with published 2D results, using different protocols, so for context only:

| Dataset | Published | Ours |
|---|---|---|
| ACDC (mean Dice) | 89.71 (TransUNet) | 89.99 |
| Chest X-ray lungs / heart, same split | 96.56 / 93.30 (HybridGNet) | 97.58 / 94.98 |
| OCT cystoid fluid | 83.34 (Ahmed et al.) | 89.95 |
| MS-CMRSeg | 88.6 (SCU, 3D) | 87.99 |
| DRIVE | 83.16 (FR-UNet) | 78.30 (one test image) |

## Qualitative results

Three held-out test samples per dataset. Each row shows the input, ground truth, prediction and error map, with per-image Dice under the prediction. In the error maps, white is correct, magenta is missed and cyan is extra. Predictions come from the hybrid model, except DRIVE, where the transformer variant was best.

### ACDC (cine cardiac MRI)

<img src="assets/results_acdc.png" width="560" alt="ACDC test samples">

RV (red), myocardium (green) and LV (blue). The LV cavity and myocardial ring follow the ground truth closely. Errors are thin boundary bands; in (a), a small false region outside the heart lowers Dice to 0.895. Mean Dice 89.99% (RV 88.75, Myo 86.68, LV 94.55).

### MS-CMRSeg (LGE cardiac MRI)

<img src="assets/results_mscmr.png" width="560" alt="MS-CMRSeg test samples">

Despite bright scar tissue and lower contrast, the predicted shapes change little. Errors show up only as thin bands at the epicardial border (per-image Dice 0.943 to 0.957).

### OCT cystoid fluid (retinal OCT)

<img src="assets/results_oct.png" width="560" alt="OCT test samples">

Large cysts in (a) and (b) are segmented almost completely. In (c), small fragmented pockets are partly missed, which lowers Dice to 0.907. Mean Dice 89.95%, against 83.34% published.

### DRISHTI-GS (fundus photography)

<img src="assets/results_drishti.png" width="560" alt="DRISHTI-GS test samples">

Optic cup (blue) and neuroretinal rim (red). The cup is accurate in every sample. Errors form a narrow ring at its edge, so the cup-to-disc geometry used in glaucoma screening is preserved. Cup Dice 90.71%.

### Chest X-ray (JSRT + PadChest)

<img src="assets/results_chest.png" width="560" alt="Chest X-ray test samples">

Right lung (red), left lung (green) and heart (blue). The lung fields are almost error-free. Most errors lie along the heart border, where the cardiac silhouette overlaps the left lung (per-image Dice 0.969 to 0.984).

### DRIVE (retinal vessels, transformer variant)

<img src="assets/results_drive.png" width="560" alt="DRIVE test samples">

(a) full view, (b) optic disc region, (c) macula. Thick vessels are captured (0.802, 0.841). Capillaries one or two pixels wide in the macula are often missed or broken (0.648).

### Dental (panoramic X-ray)

<img src="assets/results_dental.png" width="560" alt="Dental test samples">

Upper right (red), upper left (green), lower left (blue) and lower right (yellow). Quadrant labels stay consistent across the midline, even where roots overlap. Errors appear mainly at tooth borders and gaps (per-image Dice 0.901 to 0.922).

## Repository contents

```
hybrid_graph_transformer_unet.ipynb   Full pipeline: data loading, the three bottleneck models,
                                      training, evaluation (Dice, IoU, HD95, SSIM, ROC-AUC) and figures
assets/architecture.png               Framework figure
assets/dataset_samples.png            One sample input per dataset
assets/results_<dataset>.png          Test predictions and error maps for each dataset
README.md
```

## Setup

The notebook was developed and run in Google Colab on an NVIDIA A100 GPU.

```bash
git clone https://github.com/jashwanth-122/hybrid-graph-transformer-unet.git
cd hybrid-graph-transformer-unet
pip install torch torchvision torch-geometric kagglehub numpy scipy scikit-image scikit-learn matplotlib pillow
```

## Data

Sample inputs, left to right: ACDC, MS-CMRSeg, OCT, DRISHTI-GS, chest X-ray, DRIVE and dental.

![Sample input from each dataset](assets/dataset_samples.png)

Datasets are not included in this repository. Most are downloaded inside the notebook with `kagglehub`:

| Dataset | Modality | Source |
|---|---|---|
| ACDC | Cine cardiac MRI | [Official challenge site](https://www.creatis.insa-lyon.fr/Challenge/acdc/) |
| MS-CMRSeg | LGE cardiac MRI | Kaggle `anhoangvo/mscmrseg` ([official](https://zmiclab.github.io/zxh/0/mscmrseg19/)) |
| OCT cystoid fluid | Retinal OCT | Kaggle `zeeshanahmed13/intraretinal-cystoid-fluid` |
| DRISHTI-GS | Fundus photography | Kaggle `lokeshsaipureddi/drishtigs-retina-dataset-for-onh-segmentation` |
| Chest X-ray (JSRT + PadChest) | Chest X-ray | Kaggle `meyupy/chest-x-ray-segmentation-jsrt-and-padchest` |
| DRIVE | Fundus photography | Kaggle `andrewmvd/drive-digital-retinal-images-for-vessel-extraction` |
| Dental | Panoramic X-ray | Kaggle `humansintheloop/teeth-segmentation-on-dental-x-ray-images` |

A few notes on the data:
- Cardiac MRI (ACDC and MS-CMRSeg) is segmented slice by slice in 2D.
- The chest X-ray split is 268 / 57 / 58, following HybridGNet.
- DRIVE is split 17 / 2 / 1 at 512 × 512.
- The 32 dental tooth classes are merged into 4 quadrants.

## Running

1. Open `hybrid_graph_transformer_unet.ipynb` in Google Colab or Jupyter.
2. Run the setup and download cells for the dataset you want.
3. Run the training cells for the transformer, graph or hybrid variant.
4. Run the evaluation cells to report Dice, IoU, HD95, SSIM and ROC-AUC on the test split.

## Training configuration

| Setting | Value |
|---|---|
| Encoder | Residual, 4 stages; ImageNet ResNet34 on ACDC and DRISHTI-GS, from scratch elsewhere |
| Bottleneck | 512-dim tokens; 4 GraphSAGE layers (PyTorch Geometric `SAGEConv`) and/or 4 transformer layers with 8 heads |
| Loss | 0.40 × focal loss (γ = 2) + 1.00 × soft Dice loss |
| Optimizer | AdamW, learning rate 1e-4, weight decay 1e-4 |
| Scheduler | ReduceLROnPlateau on validation Dice (factor 0.5, patience 8) |
| Batch size | 8 |
| Epochs | Up to 150, early stopping with patience 15 |
| Model selection | Best validation Dice checkpoint; test split evaluated once |
| Random seed | 42 |

On ACDC, the loss adds an extra myocardium term with weight 0.30.

## Limitations

- Each setting was trained once, so there are no confidence intervals.
- DRIVE has a single test image.
- Cardiac MRI is evaluated in 2D rather than 3D.
- Layer order, depth and graph connectivity were not ablated.

## Citation

```bibtex
@inproceedings{alasyam_transgraph,
  title     = {TransGraph U-Net for Multi-Modal Segmentation},
  author    = {Alasyam, Jashwanth and Tanneru, Bhuvan and Khan, Muhammad and Copus, Belinda},
  booktitle = {Proceedings of ICICT},
  note      = {Accepted, to appear}
}
```
