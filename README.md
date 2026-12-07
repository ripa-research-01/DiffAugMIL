# DiffAug-MIL: Instance-Aware Diffusion Augmentation for Multiple Instance Learning in Weakly Supervised Pathology

Official implementation notebook for **"Instance-Aware Diffusion Augmentation for Multiple Instance Learning in Weakly Supervised Pathology."**

**Authors:** Mumtaheena Binte Ahmed, Ripa Rani Biswas, SA Hamim, SMR Al-Masud, and M. F. Mridha*

*Corresponding Author: [firoz.mridha@aiub.edu](mailto:firoz.mridha@aiub.edu)*

## Overview

**DiffAug-MIL** embeds an **Instance-Aware Diffusion Augmentation (IADA)** module directly into the Multiple Instance Learning (MIL) training loop for weakly supervised gigapixel whole-slide image (WSI) classification.

- **Frozen Feature Extraction:** Tissue patches are encoded into 1024-dimensional embeddings using the frozen **UNI ViT-L/16** pathology foundation model, with a maximum of \(N_{\max} = 1,000\) patches per slide.
- **Two-Stage Training Protocol:**
  1. **Stage 1 (Diffusion Pre-training):** A conditional latent diffusion model, consisting of a condition encoder \(\mathcal{C}\) and denoiser \(\epsilon_\theta\), is pre-trained for 20 epochs exclusively on training-fold patch embeddings and then frozen.
  2. **Stage 2 (Curriculum MIL Training):** MIL training runs without augmentation for the first \(E_{\text{start}} = 10\) epochs. From epoch 10 onward, under-attended instances (\(\tilde{a}_i < \tau_{\text{aug}}\), default \(\tau_{\text{aug}} = 0.5\)) within positive-labeled bags are dynamically augmented online with \(K = 5\) synthetic embeddings using 50-step DDIM sampling.
- **Objective and Regularization:** Focal Loss with label smoothing and dropout regularization.
- **Evaluated MIL Backbones (10):** ABMIL, CLAM, DSMIL, TransMIL, DTFD-MIL, \(\text{R}^2\text{T-MIL}\), ILRA-MIL, ACMIL, CAMIL, and AttriMIL.

## Key Results Summary

### CAMELYON17 (Internal 70/10/20 Hold-Out)

| Setting / Backbone | Key Results |
|---|---|
| CLAM and AttriMIL (DiffAug-MIL) | **84.00% Accuracy** (AttriMIL Test Loss: `0.0595`) |

### CAMELYON17 (5-Fold Patient-Level Cross-Validation)

| Setting / Backbone | Key Results |
|---|---|
| Across 10 MIL backbones | **+0.0066 Mean AUC** (6/10 improved; ACMIL: `+0.0229`, DTFD-MIL: `+0.0221`) |

### CAMELYON17 (5-Fold Leave-One-Center-Out)

| Setting / Backbone | Key Results |
|---|---|
| CLAM (DiffAug-MIL vs. Baseline) | **0.5061 vs. 0.4825 Mean AUC** (`+0.0236`, non-negative across all 5 centers) |

### CAMELYON16 (Zero-Shot External Transfer)

| Setting / Backbone | Key Results |
|---|---|
| C17 CLAM-DiffAug → C16 Official Test | **0.7069 AUC** / **0.6696 PR-AUC** / **0.7755 Sensitivity** |

### CAMELYON16 (In-Domain Official Split)

| Setting / Backbone | Key Results |
|---|---|
| ABMIL / CLAM (DiffAug-MIL) | **97.67% Accuracy** (`0.9977` AUC) / **95.35% Accuracy** (`0.9962` AUC) |

### Computational Efficiency

- **Inference overhead:** Zero additional augmentation overhead.
- **Inference time:** `0.36 ms/slide`.
- **Inference VRAM:** `89.4 MB` on an NVIDIA RTX 4090.
- **Online IADA training overhead:** `33.59 ms` per positive bag.
- **Training VRAM:** `106.2 MB`.

## Repository Structure

```text
DiffAug-MIL/
├── DiffAug_MIL.ipynb      # Main implementation notebook
├── README.md              # Project documentation
├── requirements.txt       # Python dependencies
├── .gitignore             # Ignores raw WSIs, embeddings, and checkpoints
└── LICENSE                # MIT License
```

## Datasets and Pre-trained Encoder

### 1. CAMELYON17

- **Dataset:** 500 labeled WSIs, 100 patients, and 5 centers.
- **Download:** [CAMELYON17 Grand Challenge Portal](https://camelyon17.grand-challenge.org/)

### 2. CAMELYON16

- **Dataset:** 270 training WSIs and 129 official test WSIs.
- **Download:** [CAMELYON16 Grand Challenge Portal](https://camelyon16.grand-challenge.org/)

### 3. UNI ViT-L/16 Encoder

Request non-commercial access from [Mahmood Lab (Hugging Face)](https://huggingface.co/MahmoodLab/UNI).

Export your Hugging Face access token before running feature extraction:

```bash
export HF_TOKEN="your_huggingface_token"
```

## Setup and Usage

### Requirements

- Python 3.10+
- CUDA-enabled PyTorch (recommended)
- NVIDIA GPU (recommended for efficient training)

### Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

### Running the Implementation

1. Open `DiffAug_MIL.ipynb` in Jupyter Notebook, VS Code, or Google Colab.
2. Update the dataset and embedding directory paths in the configuration cell (`TRAIN_CONFIG` / `C16_EMB_DIR`).
3. Run the notebook cells sequentially to perform the following experiments:

   - Patch feature extraction or loading pre-extracted `.pt` UNI embeddings.
   - Stage 1 conditional diffusion pre-training.
   - Stage 2 MIL training.
   - 5-fold patient-level cross-validation.
   - 5-fold Leave-One-Center-Out (LOCO) evaluation.
   - Hyperparameter sweeps for \(K\) and \(\tau_{\text{aug}}\).
   - CAMELYON16 external evaluation.

## Data and Code Availability

All architectural specifications, hyperparameter configurations, and patient-level split protocols are documented in Section 3 of the manuscript.

For questions or additional implementation resources, please contact the corresponding author:

**M. F. Mridha**  
Email: [firoz.mridha@aiub.edu](mailto:firoz.mridha@aiub.edu)
