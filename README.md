# 🌿 Plant Disease Detection and Classification Using CNN and Transfer Learning

A Deep Learning project for automated plant disease detection and classification using leaf images. Compares a **Custom CNN** built from scratch with **MobileNetV2 transfer learning** on the PlantVillage dataset.

## Overview

This project addresses the challenge of manual plant disease identification by developing a Deep Learning-based system that automatically analyzes tomato leaf images and classifies them into disease categories. Two distinct model architectures are trained on the same dataset and compared under identical experimental conditions.

## Real-World Problem

Manual identification of plant diseases requires agricultural expertise and can be time-consuming, especially when large numbers of plants need to be monitored. Delayed identification of diseases can contribute to crop damage and productivity loss. This system provides an AI-based preliminary screening tool to assist in early disease detection.

## Features

- ✅ **Custom CNN** — Built from scratch with 4 convolutional blocks
- ✅ **MobileNetV2** — Transfer learning with two-stage fine-tuning
- ✅ **Fair Comparison** — Both models trained on identical data splits
- ✅ **Comprehensive Evaluation** — Accuracy, Precision, Recall, F1-Score, Confusion Matrices
- ✅ **Grad-CAM** — Visual explanations of model predictions
- ✅ **Streamlit Demo** — Interactive web interface for disease detection
- ✅ **Webcam Support** — Real-time image capture
- ✅ **Complete Documentation** — Academic report, literature review, architecture docs

## Dataset

**PlantVillage — Tomato Subset**

- **Source:** [Kaggle](https://www.kaggle.com/datasets/arjuntejaswi/plant-village)
- **Classes:** 10 tomato disease/health categories
- **Split:** 70% Train / 15% Validation / 15% Test (stratified)

| Class | Description |
|---|---|
| Bacterial Spot | Bacterial infection with water-soaked spots |
| Early Blight | Fungal disease with concentric ring lesions |
| Late Blight | Destructive disease with dark irregular lesions |
| Leaf Mold | Pale green/yellow spots on upper leaf |
| Septoria Leaf Spot | Small circular spots with dark borders |
| Spider Mites | Pest damage causing stippling/yellowing |
| Target Spot | Dark brown lesions with concentric rings |
| Yellow Leaf Curl Virus | Viral disease causing stunting and curling |
| Mosaic Virus | Mottling and mosaic patterns on leaves |
| Healthy | No visible disease |

## Project Structure

```
plant_disease_detection/
├── data/
│   ├── raw/                    # Downloaded dataset (gitignored)
│   ├── processed/              # Train/val/test splits (gitignored)
│   └── README.md               # Dataset documentation
├── src/
│   ├── __init__.py
│   ├── config.py               # Configuration & hyperparameters
│   ├── data_preprocessing.py   # Data loading, splitting, augmentation
│   ├── custom_cnn.py           # Custom CNN architecture
│   ├── mobilenetv2.py          # MobileNetV2 transfer learning
│   ├── train.py                # Training orchestrator
│   ├── evaluate.py             # Evaluation & comparison
│   ├── predict.py              # Single-image prediction
│   ├── gradcam.py              # Grad-CAM visualization
│   └── utils.py                # Utility functions
├── models/                     # Saved trained models (gitignored)
├── results/
│   ├── plots/                  # Accuracy/loss curves
│   ├── confusion_matrices/     # Confusion matrix heatmaps
│   ├── metrics/                # JSON metrics files
│   └── comparison/             # Model comparison charts
├── app/
│   └── app.py                  # Streamlit demo interface
├── docs/
│   ├── project_report.md       # Academic report
│   ├── literature_review.md    # Related works
│   └── architecture.md         # System architecture
├── download_dataset.py         # Dataset download script
├── requirements.txt
├── AAT_REQUIREMENTS.md         # AAT checklist
└── README.md
```

## Installation & Setup (Windows PowerShell)

### Prerequisites
- Python 3.10+ installed
- pip package manager

### Setup

```powershell
# Navigate to project directory
cd plant_disease_detection

# Create virtual environment (recommended)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

## Usage

### 1. Download & Prepare Dataset

```powershell
# Automated download (requires Kaggle API key)
python download_dataset.py

# Or manual: download from Kaggle, extract Tomato___ folders to data/raw/, then:
python download_dataset.py --skip-download
```

### 2. Train Models

```powershell
# Train Custom CNN
python -m src.train --model custom_cnn

# Train MobileNetV2
python -m src.train --model mobilenetv2

# Train both models
python -m src.train --model all

# Quick test (2 epochs, to verify pipeline works)
python -m src.train --model all --quick-test
```

### 3. Evaluate & Compare Models

```powershell
python -m src.evaluate
```

This generates all metrics, plots, confusion matrices, and comparison charts in the `results/` directory.

### 4. Run Demo Application

```powershell
streamlit run app/app.py
```

### Google Colab

For GPU-accelerated training:
1. Upload the `src/` directory and `data/` to Google Colab
2. Install requirements: `!pip install -r requirements.txt`
3. Run training: `!python -m src.train --model all`
4. Run evaluation: `!python -m src.evaluate`

## Models & Empirical Results

Training and test evaluation executed on CPU across all 15,998 PlantVillage Tomato subset images (11,194 Train / 2,400 Val / 2,404 Test, 70/15/15 split).

| Metric | Custom CNN (From Scratch) | MobileNetV2 (Transfer Learning) |
|---|---|---|
| **Architecture** | 4 Conv Blocks + GAP + Dense | ImageNet Backbone + Fine-Tuned Top 30 |
| **Total Parameters** | 490,314 | 2,588,490 |
| **Trainable Parameters** | 489,354 | 1,856,906 (Stage 2) |
| **Test Accuracy** | **63.39%** (0.6339) | **79.78%** (0.7978) |
| **Macro Precision** | **62.11%** (0.6211) | **81.62%** (0.8162) |
| **Macro Recall** | **56.65%** (0.5665) | **76.78%** (0.7678) |
| **Macro F1-Score** | **54.76%** (0.5476) | **76.87%** (0.7687) |
| **Training Time (CPU)** | 2,280.96 s (~38.02 min) | 542.21 s (~9.04 min) |

All evaluation artifacts, confusion matrices, and metrics JSON logs are saved under the `results/` directory.

## Limitations

- Trained on controlled lab images (PlantVillage) — may experience domain shift on field images
- Restricted to 10 tomato plant health categories
- Slight visual confusion between `Spider_mites` damage and `healthy` leaves under specific lighting
- Preliminary AI screening tool — not a replacement for professional agricultural diagnosis

## Future Scope

- Expand to more crops and diseases
- Mobile application for field deployment
- Real-time monitoring with IoT integration
- Ensemble methods combining both models
- Data collection from actual field conditions

## References

1. Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). "Using Deep Learning for Image-Based Plant Disease Detection." *Frontiers in Plant Science*, 7, 1419. DOI: 10.3389/fpls.2016.01419
2. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L. C. (2018). "MobileNetV2: Inverted Residuals and Linear Bottlenecks." *CVPR 2018*.
3. Ferentinos, K. P. (2018). "Deep learning models for plant disease detection and diagnosis." *Computers and Electronics in Agriculture*, 145, 311-318.
4. PlantVillage Dataset: https://www.kaggle.com/datasets/arjuntejaswi/plant-village

## ⚠️ Disclaimer

This system provides **AI-based preliminary screening only**. It does not replace professional agricultural diagnosis. Users should consult agricultural experts for confirmation and treatment decisions. The system does not provide pesticide or treatment recommendations.

## License

MIT License
