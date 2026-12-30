# System Architecture

## 1. System Overview

The Plant Disease Detection and Classification system is an AI-based tool that uses Deep Learning to classify tomato leaf diseases from images. It employs two distinct model architectures — a Custom CNN built from scratch and MobileNetV2 with transfer learning — trained on the PlantVillage dataset, enabling comparative performance analysis.

## 2. Data Flow Diagram

```
Plant Leaf Image
       ↓
Image Acquisition (Upload / Webcam)
       ↓
Preprocessing (Resize 224×224, Normalize to [0,1])
       ↓
Data Augmentation (Training Only)
(Horizontal Flip, Rotation ±15°, Zoom ±10%, Shift ±10%, Brightness ±10%)
       ↓
   ┌────────────────┐
   │                │
   ↓                ↓
Custom CNN     MobileNetV2
   ↓                ↓
Prediction      Prediction
   │                │
   └───────┬────────┘
           ↓
   Model Evaluation
           ↓
 Performance Comparison
           ↓
 Disease Classification
           ↓
  Early Warning Output
```

## 3. Custom CNN Architecture

A custom Convolutional Neural Network built from scratch, not based on any pretrained model.

| Layer | Output Shape | Parameters |
|---|---|---|
| Input | (224, 224, 3) | 0 |
| Conv2D (32 filters, 3×3, same) | (224, 224, 32) | 896 |
| BatchNormalization | (224, 224, 32) | 128 |
| ReLU Activation | (224, 224, 32) | 0 |
| MaxPooling2D (2×2) | (112, 112, 32) | 0 |
| Conv2D (64 filters, 3×3, same) | (112, 112, 64) | 18,496 |
| BatchNormalization | (112, 112, 64) | 256 |
| ReLU Activation | (112, 112, 64) | 0 |
| MaxPooling2D (2×2) | (56, 56, 64) | 0 |
| Conv2D (128 filters, 3×3, same) | (56, 56, 128) | 73,856 |
| BatchNormalization | (56, 56, 128) | 512 |
| ReLU Activation | (56, 56, 128) | 0 |
| MaxPooling2D (2×2) | (28, 28, 128) | 0 |
| Conv2D (256 filters, 3×3, same) | (28, 28, 256) | 295,168 |
| BatchNormalization | (28, 28, 256) | 1,024 |
| ReLU Activation | (28, 28, 256) | 0 |
| MaxPooling2D (2×2) | (14, 14, 256) | 0 |
| GlobalAveragePooling2D | (256) | 0 |
| Dense (256, ReLU) | (256) | 65,792 |
| Dropout (0.4) | (256) | 0 |
| Dense (128, ReLU) | (128) | 32,896 |
| Dropout (0.3) | (128) | 0 |
| Dense (10, Softmax) | (10) | 1,290 |

**Total Parameters:** 490,314 (Trainable: 489,354, Non-trainable BN params: 960)
**Optimizer:** Adam (Initial LR = 0.001, reduced to 0.0005)
**Loss:** Categorical Crossentropy

## 4. MobileNetV2 Architecture (Transfer Learning)

### Why Transfer Learning?
Transfer learning leverages features learned from the ImageNet dataset (1.2 million images, 1000 classes). The lower layers of MobileNetV2 have already learned general visual features (edges, textures, shapes) that are useful for plant disease classification. This allows:
- Faster convergence
- Better accuracy with limited training data
- Reduced training time

### Architecture

| Component | Details |
|---|---|
| Base Model | MobileNetV2 (ImageNet pretrained, `include_top=False`) |
| Added: GlobalAveragePooling2D | Reduces feature maps to 1D vector |
| Added: Dense (256, ReLU) | Classification layer |
| Added: Dropout (0.4) | Regularization |
| Added: Dense (10, Softmax) | Output layer |

### Two-Stage Training

**Stage 1 — Feature Extraction:**
- All base layers FROZEN (154 layers)
- Only classification head is trained
- Epochs completed: 5
- Learning rate: 0.001
- Trainable parameters: 330,506

**Stage 2 — Fine-Tuning:**
- Top 30 layers of base model UNFROZEN
- Both top base layers and head are trained
- Epochs completed: 5
- Learning rate: 0.0001 (fine-tuning rate)
- Trainable parameters: 1,856,906

**Total Parameters:** 2,588,490 (Trainable Stage 2: 1,856,906, Non-trainable: 731,584)

## 5. Training Pipeline

- Both models use the **same** train/validation/test split (70/15/15, stratified)
- Random seed: 42 (for reproducibility)
- Batch size: 32
- Callbacks:
  - **EarlyStopping:** patience=10, monitors val_loss, restores best weights
  - **ModelCheckpoint:** Saves best model based on val_loss
  - **ReduceLROnPlateau:** Reduces learning rate by 0.5 when val_loss plateaus (patience=5)

## 6. Evaluation Pipeline

For each model, the following are computed on the **held-out test set**:
- Test accuracy
- Precision (per-class and macro average)
- Recall (per-class and macro average)
- F1-Score (per-class and macro average)
- Confusion matrix
- Classification report

Plots generated:
- Training vs validation accuracy curves
- Training vs validation loss curves
- Confusion matrix heatmaps
- Model comparison bar chart

## 7. Prediction Pipeline

```
Input Image (upload or webcam)
       ↓
Load & Resize to 224×224
       ↓
Normalize pixel values to [0, 1]
       ↓
Add batch dimension → (1, 224, 224, 3)
       ↓
Model.predict()
       ↓
argmax → Predicted class index
       ↓
Map to class name + confidence score
       ↓
Look up disease information
       ↓
(Optional) Generate Grad-CAM heatmap
       ↓
Display results with disclaimer
```

## 8. Technology Stack

| Technology | Version | Purpose |
|---|---|---|
| Python | 3.13 | Programming language |
| TensorFlow/Keras | 2.20 | Deep Learning framework |
| NumPy | 2.3 | Numerical computing |
| OpenCV | 5.0 | Image processing |
| scikit-learn | 1.7 | Evaluation metrics |
| Matplotlib | 3.10 | Plotting |
| Seaborn | — | Statistical visualization |
| Streamlit | 1.50 | Demo interface |
| Pillow | — | Image loading |
