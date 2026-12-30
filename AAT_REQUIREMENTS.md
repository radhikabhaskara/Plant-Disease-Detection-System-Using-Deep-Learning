# AAT Requirements Checklist

This document maps each Deep Learning AAT requirement to the specific project files and sections where it is implemented.

## Compliance Summary

| # | Requirement | Status | Implementation Location |
|---|---|---|---|
| 1 | Relevant Deep Learning topic | ✅ | Plant disease detection using CNN — entire project |
| 2 | Real-world application | ✅ | `docs/project_report.md` (Section 7), `README.md` |
| 3 | Problem statement | ✅ | `docs/project_report.md` (Section 5), `app/app.py` (Home page) |
| 4 | Objectives | ✅ | `docs/project_report.md` (Section 6) — 11 objectives |
| 5 | Team member roles | ✅ | `docs/project_report.md` (Team Roles section) |
| 6 | Related work / background study | ✅ | `docs/literature_review.md` — 5 real published papers |
| 7 | Project design | ✅ | `docs/architecture.md`, `src/` modules |
| 8 | Implementation | ✅ | `src/custom_cnn.py`, `src/mobilenetv2.py`, `src/train.py` |
| 9 | At least two Deep Learning models | ✅ | Model 1: Custom CNN (`src/custom_cnn.py`), Model 2: MobileNetV2 (`src/mobilenetv2.py`) |
| 10 | Performance analysis | ✅ | `src/evaluate.py`, `results/metrics/`, `results/plots/` |
| 11 | Mandatory model comparison | ✅ | `src/evaluate.py` (`compare_models`), `results/comparison/`, `app/app.py` (Model Comparison page) |
| 12 | Demonstration | ✅ | `app/app.py` — Streamlit interface with upload, webcam, model selection |
| 13 | Documentation | ✅ | `docs/project_report.md` (26 sections), `docs/literature_review.md`, `docs/architecture.md` |
| 14 | Conclusion | ✅ | `docs/project_report.md` (Section 25) |

---

## Detailed Mapping

### 1. Relevant Deep Learning Topic
The entire project is built around Deep Learning for image classification. Two CNN-based models (Custom CNN and MobileNetV2) are used for plant disease detection, which is a well-established application of convolutional neural networks.

### 2. Real-World Application
The project addresses crop disease monitoring in agriculture. The problem statement and real-world application sections in `docs/project_report.md` explain how automated disease detection can assist farmers in early identification, reducing crop loss.

### 3. Problem Statement
Defined in `docs/project_report.md` Section 5: "Manual identification of plant diseases requires agricultural expertise and can be time-consuming..." Also displayed on the Home page of the Streamlit app.

### 4. Objectives
Eleven specific objectives are listed in `docs/project_report.md` Section 6, covering dataset preparation, model development, training, evaluation, comparison, and demonstration.

### 5. Team Member Roles
`docs/project_report.md` includes a Team Roles section with four member slots and their assigned responsibilities (dataset preprocessing, CNN development, transfer learning, evaluation/documentation). Names should be replaced with actual team members.

### 6. Related Work / Background Study
`docs/literature_review.md` reviews 5 real published papers:
1. Mohanty et al. (2016) — PlantVillage + Deep Learning
2. Ferentinos (2018) — CNN architectures for plant disease
3. Too et al. (2019) — Comparative study of fine-tuning
4. Agarwal et al. (2020) — Tomato leaf disease detection
5. Sandler et al. (2018) — MobileNetV2 architecture

All papers are real, with verifiable DOIs and publication details.

### 7. Project Design
`docs/architecture.md` contains the complete system architecture including data flow diagrams, model architectures, training pipeline, and evaluation pipeline. The `src/` directory implements the design.

### 8. Implementation
- `src/custom_cnn.py` — Custom CNN model built from scratch
- `src/mobilenetv2.py` — MobileNetV2 with transfer learning
- `src/train.py` — Training orchestrator
- `src/data_preprocessing.py` — Data pipeline
- `src/evaluate.py` — Evaluation pipeline
- `src/predict.py` — Prediction utilities
- `src/gradcam.py` — Grad-CAM explainability

### 9. At Least Two Deep Learning Models
**Model 1: Custom CNN** (`src/custom_cnn.py`)
- Built entirely from scratch using Conv2D, BatchNormalization, MaxPooling, Dense layers
- ~490,314 parameters
- NOT a pretrained model

**Model 2: MobileNetV2** (`src/mobilenetv2.py`)
- Transfer learning with ImageNet pretrained weights
- Two-stage training (frozen → fine-tuned)
- ~2,588,490 parameters

### 10. Performance Analysis
`src/evaluate.py` computes for both models on the held-out test set (2,404 images):
- **Custom CNN:** Accuracy 63.39%, Macro Precision 62.11%, Macro Recall 56.65%, Macro F1 54.76%
- **MobileNetV2:** Accuracy 79.78%, Macro Precision 81.62%, Macro Recall 76.78%, Macro F1 76.87%
- Per-class classification reports saved to `results/metrics/cnn_metrics.json` and `results/metrics/mobilenet_metrics.json`
- Confusion matrix heatmaps saved to `results/confusion_matrices/`
- Training/Validation learning curves saved to `results/plots/`

### 11. Mandatory Model Comparison
This is the **most critical AAT requirement**.

`src/evaluate.py` includes:
- `compare_models()` — Generates comparison bar chart (`results/comparison/model_comparison.png`)
- `generate_comparison_table()` — Produces comparison JSON/CSV table (`results/comparison/model_comparison_table.json`)
- Streamlit App: Dedicated "📊 Model Comparison" dashboard page loading JSON dynamically
- **Empirical Findings:** MobileNetV2 achieved +16.39% higher test accuracy and trained **4.2x faster** (542.2s vs 2281.0s) than Custom CNN.

### 12. Demonstration
`app/app.py` provides a Streamlit interface with:
- Image upload and webcam capture
- Model selection (Custom CNN / MobileNetV2 / Compare Both)
- Prediction results with confidence scores
- Grad-CAM visualization
- Model comparison dashboard
- Dataset information page

### 13. Documentation
`docs/project_report.md` contains 26 sections covering:
Abstract, Introduction, Background, Problem Statement, Objectives, Real-world Application, Related Work, Research Gap, Dataset Description, Preprocessing, Augmentation, Methodology, Architecture, CNN Architecture, MobileNetV2 Architecture, Training, Experimental Setup, Evaluation Metrics, Results, Comparison, Demonstration, Limitations, Future Scope, Conclusion, References.

### 14. Conclusion
`docs/project_report.md` Section 25 provides a conclusion summarizing the project findings, the comparison between the two models, and the contribution of the work.
