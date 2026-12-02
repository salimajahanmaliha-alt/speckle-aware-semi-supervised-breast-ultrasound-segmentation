<h1 align="center">Speckle-Aware Semi-Supervised<br>Breast Ultrasound Lesion Segmentation</h1>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.9%2B-blue">
  <img alt="TensorFlow" src="https://img.shields.io/badge/TensorFlow-2.x-orange">
  <img alt="Dataset" src="https://img.shields.io/badge/Dataset-BUSI-green">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-yellow">
  <img alt="Status" src="https://img.shields.io/badge/Status-Academic%20Mini%20Project-lightgrey">
</p>

<p align="center">
  A single Jupyter notebook (TensorFlow / Keras) that studies how <b>speckle noise</b> can be handled inside a
  <b>Mean Teacher</b> semi-supervised pipeline for breast ultrasound lesion segmentation on the <b>BUSI</b> dataset.
</p>

> **Mini project**  
> Department of Computer Science & Engineering  
> East West University, Dhaka, Bangladesh

---

## Overview

The notebook trains a small U-Net with only **20 % labeled data**, compares several speckle-aware and
literature-inspired semi-supervised variants, and reports leakage-free, multi-seed, robustness,
calibration and uncertainty analyses.

## Highlights

- **Leakage-free evaluation:** near-duplicate BUSI images are grouped and split by group (80 / 10 / 10).
- **Physics-informed speckle augmentation:** gamma-distributed speckle with depth attenuation, with a numerical physics check.
- **SA-MT variants:** cross-view consistency, LCV reliability weighting, clean-teacher view, hard-patch weighting, boundary loss, pseudo-label gate, acoustic-edge-aware loss, morphology consistency.
- **Thorough evaluation:** Dice, IoU, precision, sensitivity, HD95, bootstrap CIs, Wilcoxon tests, calibration (ECE / Brier) and MC-Dropout uncertainty.

---

## What is in the notebook

| Stage | What it does |
|---|---|
| **Data** | Loads BUSI (benign + malignant, normal images excluded), resizes, builds binary masks |
| **Leakage control** | Finds near-duplicate images (`duplicate_groups`) and splits **by group** (80 / 10 / 10 train / val / test) |
| **Denoising benchmark** | Median, bilateral, Lee, NLM, Perona-Malik, DnCNN, DnCNN trained on multi-filter pseudo-clean targets; compared with PSNR / SSIM / CNR on simulated and real speckle |
| **Speckle model** | Physics-informed speckle perturbation layer (gamma-distributed speckle + depth attenuation) used as a strong augmentation, with a numerical physics check |
| **Backbone** | Plain U-Net or dual-stream U-Net (`ARCH`), optional MC-Dropout |
| **Semi-supervised training** | Mean Teacher with warm-up, consistency ramp-up and EMA teacher |
| **SA-MT variants** | Cross-view consistency, local-coefficient-of-variation (LCV) reliability weighting, clean-teacher view, hard-patch weighting, boundary-weighted loss, statistical pseudo-label gate, acoustic-edge-aware (AEA) loss, morphology consistency |
| **Pre-training studies** | Simulated speckle phantoms and edge/dark-region pretext tasks |
| **Evaluation** | Dice, IoU, precision, sensitivity, HD95, benign/malignant Dice, size-wise Dice, bootstrap CIs, Wilcoxon tests |
| **Extra studies** | Multi-seed runs, label-fraction study (5 / 10 / 20 / 50 %), robustness to stronger speckle, leakage study (group vs random split), MC-Dropout uncertainty, ECE / Brier calibration, optional external-dataset test |

---

## Literature → code map

| Literature | Gap addressed | Where in the notebook |
|---|---|---|
| Denoising benchmark (multi-filter pseudo-clean targets) | Denoising the raw image does not always help | `RUN_DENOISE_ABLATION`, `pseudo_clean`, `dl_pc` |
| Multiscale Switch | Warm-up, largest connected component, 8:1:1 split | `warmup_epochs`, `lcc_binary`, `TRAIN_FRAC` |
| HDC | Clean teacher, noisy student | `fview` (SA-MT v2) |
| PH-Net | Hard patches, BUSI protocol | `hard_patch_weight` |
| Mean Teacher (Tarvainen & Valpola) | Base framework | `train_mean_teacher` |
| RA-UGMT (Farooq et al.) | Uncertainty weighting | `binary_entropy` (`ent`) |
| PBNet | Boundary loss | `bce_dice_boundary_loss` |
| Trustworthy BUS (MC-Dropout) | BUSI duplicates, MC-Dropout, calibration | `duplicate_groups`, `MCDropout`, `mc_predict`, `ece_score` |
| Externally Validated MTL | Shape features, external test | `morph_features`, `load_external` |
| Behboodi (ISBI 2020) | Simulated speckle pre-training | `make_phantoms` |
| CR-SSL | Pretext pre-training | `pretext_targets` |
| Shadow-aware (Chen, TMI 2023) | Acoustic shadow | `statistical_pseudo_label_gate` |
| Tauber (LCV) | Speckle statistics | `lcv_map`, `speckle_reliability` |
| PCCS, Curated BUSI, BUS-Set | Malignant bias, leakage, lesion-size bias | benign/malignant Dice, `leakage_study`, size-wise Dice |

Full bibliographic details are in the accompanying paper / `references.bib`.

---

## Repository structure

```text
.
├── speckle_aware_segmentation.ipynb   # the full pipeline (single notebook)
├── requirements.txt                   # Python dependencies
├── README.md
├── LICENSE
├── CITATION.cff
└── .gitignore
```

---

## Installation

**Requirements:** Python 3.9+, TensorFlow 2.x (GPU recommended).

```bash
git clone https://github.com/salimajahanmaliha-alt/speckle-aware-semi-supervised-breast-ultrasound-segmentation.git
cd speckle-aware-semi-supervised-breast-ultrasound-segmentation
pip install -r requirements.txt
```

## Dataset

BUSI (Breast Ultrasound Images Dataset) from Kaggle:  
https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset

Original paper: Al-Dhabyani et al., *Dataset of breast ultrasound images*, Data in Brief, 2020.

The notebook searches `/kaggle/input`, `/content` and `~/.cache/kagglehub` for a folder that contains
`benign/` and `malignant/`.

> Images are **not** included in this repository.

## How to run

1. Open `speckle_aware_segmentation.ipynb` on **Kaggle** (GPU T4) or **Colab**, or locally in Jupyter.
2. Make sure the BUSI folder is available (Kaggle: *Add Input*).
3. Choose a mode in the first code cell:

| Flag | Effect |
|---|---|
| `LAB_MODE = True` | 128 × 128 images, fewer epochs, quick lab-scale run |
| `FAST_MODE = True` | Short smoke test with 3 extra variants and optional studies off |
| `FULL_MODE` (default when `FAST_MODE = False`) | Every study switched on; the notebook estimates about 75 minutes on a Kaggle T4 |

4. Run all cells top to bottom.

**Key settings**

| Setting | Default | Meaning |
|---|---|---|
| `LABEL_FRAC` | `0.2` | Fraction of labeled training data |
| `SEED` | `42` | Main random seed |
| `SEEDS` | `1, 2, 3` | Seeds for the multi-seed study |
| `SAMT_SET` | `core` / `fast` / `full` | Which SA-MT variants to run |

## Results

Results below are from one **`LAB_MODE`** run (128 × 128 images, 25 epochs, seed 42, 20 % labels, group-wise split).
Split sizes: train 513 (102 labeled, 411 unlabeled), validation 66, test 68 images.
Numbers change with mode, seed and GPU, so rerun the notebook to reproduce your own.

### Test set: segmentation

| Method | Dice | Dice 95 % CI | IoU | HD95 (px) ↓ |
|---|---|---|---|---|
| Supervised-only (20 % labels) | 0.5677 | [0.502, 0.633] | 0.4503 | 27.99 |
| Mean Teacher + speckle perturbation (baseline) | 0.5421 | [0.473, 0.608] | 0.4275 | 34.89 |
| MT + entropy weight | 0.5902 | [0.519, 0.658] | 0.4776 | 26.16 |
| SA-MT (cross-view + LCV) | 0.5727 | [0.507, 0.636] | 0.4547 | 29.99 |
| SA-MT v2 (clean-teacher + LCV) | 0.5869 | [0.520, 0.649] | 0.4668 | 31.00 |
| MT + hard-patch weight | **0.5973** | [0.529, 0.663] | 0.4851 | 25.25 |
| MT + boundary-weighted loss | 0.5937 | [0.522, 0.662] | **0.4895** | 25.44 |
| MT + statistical pseudo-label gate | 0.5245 | [0.461, 0.587] | 0.4030 | 33.44 |
| MT + acoustic-edge-aware loss (AEA) | 0.5750 | [0.507, 0.643] | 0.4621 | 27.03 |
| SA-MT v2 + gate + AEA (full) | 0.5746 | [0.502, 0.651] | 0.4718 | 26.70 |
| MT + morphology consistency | 0.5555 | [0.488, 0.626] | 0.4454 | 30.12 |
| Supervised + phantom pre-training | 0.5770 | [0.511, 0.642] | 0.4596 | 31.39 |
| Supervised + pretext pre-training | 0.5802 | [0.505, 0.653] | 0.4729 | **24.98** |
| Upper bound (100 % labels) | 0.5962 | [0.536, 0.659] | 0.4742 | 29.43 |

Best value in each column among the 20 %-label methods is in bold.

### Test set: benign vs malignant Dice

| Method | Benign | Malignant |
|---|---|---|
| Supervised-only (20 % labels) | 0.5584 | 0.5861 |
| Mean Teacher + speckle perturbation (baseline) | 0.5310 | 0.5638 |
| SA-MT (cross-view + LCV) | 0.5373 | 0.6419 |
| MT + hard-patch weight | 0.5770 | 0.6369 |
| MT + boundary-weighted loss | 0.5851 | 0.6106 |
| Upper bound (100 % labels) | 0.5858 | 0.6167 |

### Other findings

- **Significance:** after Holm correction, only *MT + hard-patch weight* is significantly better than the Mean Teacher baseline (ΔDice = +0.055, p<sub>Holm</sub> = 0.020). The other differences are not significant on this 68-image test set.
- **Leakage:** with a random split, 29.2 % of test images have a near-duplicate in train, and supervised Dice is 0.6930. With the group split, this drops to 0 % and Dice is 0.5677. Random splits therefore inflate the score.
- **Calibration (ECE):** lowest for *MT + morphology consistency* (0.0154), *MT + AEA* (0.0157) and *MT + statistical gate* (0.0171). The supervised-only model has an ECE of 0.0432.
- **Robustness:** see the robustness table in the notebook (Dice under stronger speckle, L = 40 down to L = 3).

> These are lab-scale results from a small test set (68 images), so confidence intervals are wide and the methods overlap heavily. Treat the comparison as indicative, not conclusive.

## Citation

If you use this code, please cite it (also see `CITATION.cff`):

```bibtex
@misc{jahan2026speckleaware,
  author       = {Salima Jahan},
  title        = {Speckle-Aware Semi-Supervised Breast Ultrasound Lesion Segmentation},
  year         = {2026},
  howpublished = {\url{https://github.com/salimajahanmaliha-alt/speckle-aware-semi-supervised-breast-ultrasound-segmentation}},
  note         = {Source code}
}
```

## Authors

Salima Jahan  
Email: [2023-2-60-075@std.ewubd.edu](mailto:2023-2-60-075@std.ewubd.edu)

Department of Computer Science & Engineering  
East West University, Dhaka, Bangladesh

## Disclaimer

This is an academic mini project for research and education. It is **not** a medical device and must not be used for clinical decisions.

## License

Released under the [MIT License](LICENSE).
