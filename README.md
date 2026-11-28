# Pneumonia Classification using Deep Learning

A biomedical image classification project developed as part of my Dual Degree Thesis at IIT Madras. This repository explores chest X-ray classification using a custom VGG-inspired convolutional neural network (CNN) in PyTorch, with emphasis on exploratory data analysis, class imbalance, optimization stability, and reproducible evaluation.

## Dataset

The project uses [PneumoniaMNIST](https://medmnist.com/) from the MedMNIST collection, with 64 × 64 grayscale chest X-rays and two classes: **Normal (0)** and **Pneumonia (1)**.

| Split | Images | Normal | Pneumonia |
|---|---:|---:|---:|
| Training | 4,708 | 1,214 | 3,494 |
| Validation | 524 | 135 | 389 |
| Test | 624 | 234 | 390 |
| **Total** | **5,856** | **1,583** | **4,273** |

Approximately 74.2% of training images belong to the pneumonia class. Balanced accuracy and class-specific metrics are therefore reported alongside standard accuracy.

## Exploratory Data Analysis

- Visualized representative and class-average chest X-rays.
- Compared mean image intensity distributions using kernel density estimation (KDE) and box plots.
- Generated pixel-wise standard deviation and inter-class intensity difference heatmaps.
- Normalized pixel intensities from `[0, 255]` to `[0, 1]` and preserved the original dataset splits.

These analyses characterize image variation and potential class differences; they do not directly rebalance the dataset.

## Model Architecture

The baseline is a lightweight, VGG-inspired CNN trained from scratch.

```text
Input: 1 × 64 × 64
        ↓
Conv2D (1 → 16, 3 × 3, padding=1) → ReLU → MaxPool (2 × 2)
        ↓
16 × 32 × 32
        ↓
Conv2D (16 → 32, 3 × 3, padding=1) → ReLU → MaxPool (2 × 2)
        ↓
32 × 16 × 16
        ↓
Flatten (8,192 features)
        ↓
Linear (8,192 → 128) → ReLU
        ↓
Linear (128 → 2)
        ↓
Normal / Pneumonia logits
```

The model uses two convolutional blocks for spatial feature extraction and a fully connected classifier. PyTorch's `CrossEntropyLoss` operates directly on the two output logits.

## Training and Reproducibility

| Configuration | Value |
|---|---|
| Framework | PyTorch |
| Optimizer | Adam |
| Loss | Cross-entropy (unweighted) |
| Batch size | 64 |
| Learning rates explored | 0.001, 0.002 |
| Final learning rate | 0.001 |
| Final training epochs | 18 |
| Final random seed | 42 |
| Device support | CUDA, Apple MPS, CPU |

The notebook implements separate training and evaluation loops, tracks loss and accuracy, and uses extended 40-epoch experiments to investigate overfitting and learning-rate sensitivity.

Two exploratory unseeded runs produced test accuracies of 87.02% (15 epochs) and 80.29% (20 epochs), a difference of 6.73 percentage points. Because both training duration and random state differed, this gap cannot be attributed solely to random initialization. The final experiment fixes the random seed and uses a selected 18-epoch training schedule. Seeding helps reproducibility but does not eliminate variability across seeds or prevent overfitting by itself.

## Results

Saved notebook results on the official 624-image test split for the final configuration (seed 42, 18 epochs):

| Metric | Result |
|---|---:|
| Test accuracy | 86.86% |
| Balanced accuracy | 82.91% |
| Pneumonia precision | 83.33% |
| Pneumonia recall (sensitivity) | 98.72% |
| Pneumonia F1-score | 90.38% |
| Normal-class recall (specificity) | 67.09% |
| Test cross-entropy loss | 0.6975 |

### Confusion Matrix

| Actual / Predicted | Normal | Pneumonia |
|---|---:|---:|
| Normal | 157 | 77 |
| Pneumonia | 5 | 385 |

The confusion matrix is reconstructed from the saved metrics and test-class counts. The model detects most pneumonia-positive samples, but its lower specificity indicates a substantial false-positive rate. Balanced accuracy captures this trade-off by averaging sensitivity and specificity.

These results describe a saved experimental run, not clinical validation or a multi-seed average.

## Repository Structure

```text
Pneumonia-Classification/
├── EDA.ipynb                  # Exploratory analysis and normalization
├── classification.ipynb       # CNN training, optimization and evaluation
├── pneumoniamnist_64.npz       # Dataset with predefined splits
├── AIBD Final Report.pdf       # Accompanying project report
└── README.md
```

## Getting Started

1. Clone the repository:

   ```bash
   git clone https://github.com/SreelathaVS/Pneumonia-Classification.git
   cd Pneumonia-Classification
   ```

2. Install dependencies in a compatible Python environment:

   ```bash
   pip install torch numpy matplotlib seaborn scikit-learn notebook
   ```

3. Launch Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

4. Run `EDA.ipynb` first to generate `pneumoniamnist_normalized.npz`.
5. Run `classification.ipynb` to reproduce the training experiments and test-set evaluation. The notebook automatically selects an available GPU or CPU. Exact numerical reproducibility can vary with hardware and library versions.

## Future Work

- Compare the baseline against deeper CNNs and ResNet architectures.
- Investigate class-weighted loss, data augmentation and decision-threshold calibration to improve specificity.
- Explore Grad-CAM for model interpretability and inspect failure cases.
- Report mean and standard deviation across multiple independent seeds.
- Reserve the test set for final evaluation after validation-based model selection; investigate external dataset validation and domain shift.
- Explore transformer-based medical imaging models as part of the broader thesis.

## Acknowledgements

- MedMNIST / PneumoniaMNIST dataset contributors.
- IIT Madras, Dual Degree Thesis under the guidance of Prof. Jayaganthan.

This repository is intended for academic research and educational purposes, not clinical diagnosis.
