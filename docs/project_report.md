# Plant Disease Detection and Classification Using CNN and Transfer Learning

## 1. Title
Plant Disease Detection and Classification Using CNN and Transfer Learning

## 2. Abstract
Plant diseases are a major threat to food security, but their rapid identification remains difficult in many parts of the world due to the lack of necessary infrastructure and expertise. In this project, we develop a deep learning-based image classification system for the automated detection of plant diseases. We employ the widely used PlantVillage dataset, focusing specifically on the tomato subset consisting of 10 distinct classes (9 disease classes and 1 healthy class). The project implements, trains, and compares two models: a Custom Convolutional Neural Network (CNN) built from scratch, and a transfer learning approach using MobileNetV2. We conduct a comprehensive experimental comparison between the models to evaluate their performance in terms of accuracy, precision, recall, and computational efficiency. Furthermore, we encapsulate our predictive models in a user-friendly Streamlit web application, allowing for real-time disease detection from uploaded plant leaf images.

## 3. Introduction
Agriculture is the backbone of the global economy and essential for food security. However, plant diseases significantly reduce crop yield and quality. Traditional methods of disease diagnosis require manual inspection by agricultural experts, which is time-consuming, expensive, and prone to human error. With the advent of computer vision and deep learning, automated systems can provide rapid and accurate diagnosis based solely on leaf imagery. Such automation allows farmers to identify diseases early, apply precise treatments, reduce the use of toxic pesticides, and ultimately improve agricultural productivity.

## 4. Background
Deep Learning, specifically Convolutional Neural Networks (CNNs), has revolutionized computer vision tasks such as image classification, object detection, and segmentation. CNNs automatically learn hierarchical feature representations from raw pixel data, making them highly effective for identifying patterns in images like plant leaves. Transfer learning further enhances these capabilities by leveraging pre-trained models (like MobileNetV2 trained on ImageNet) and fine-tuning them for specific tasks. This technique often yields higher accuracy, especially when labeled data is limited, and significantly reduces training time.

## 5. Problem Statement
Manual identification of plant diseases requires agricultural expertise and can be time-consuming, especially when large numbers of plants need to be monitored. Delayed identification of diseases can contribute to crop damage and productivity loss. Therefore, this project aims to develop a Deep Learning-based plant disease classification system that can automatically analyze plant leaf images and identify possible disease categories, providing an early indication that can assist users in further inspection.

## 6. Objectives
1. To understand the challenges of manual plant disease identification.
2. To collect and preprocess a suitable dataset (PlantVillage) for training deep learning models.
3. To design and implement a custom Convolutional Neural Network (CNN) from scratch for disease classification.
4. To implement a transfer learning approach using the MobileNetV2 architecture.
5. To train both models under identical experimental setups and dataset splits.
6. To evaluate the models using appropriate metrics (Accuracy, Precision, Recall, F1-Score).
7. To perform a comprehensive comparative analysis between the Custom CNN and MobileNetV2.
8. To handle potential issues like overfitting using Data Augmentation, Dropout, and Early Stopping.
9. To deploy the trained models using a Streamlit web application for demonstration.
10. To extensively document the system architecture, methodology, and results.
11. To identify the limitations of the current approach and propose future research directions.

## 7. Real-world Application
This project directly applies to precision agriculture and food security. An automated plant disease detection system can serve as an early warning tool for farmers, agricultural extension workers, and agronomists. Deployed via a mobile application or web portal, it empowers users with limited botanical expertise to diagnose crop health quickly, enabling timely interventions that save crops and improve yields.

## 8. Related Work / Literature Review
Please refer to [docs/literature_review.md](literature_review.md) for a detailed review of related academic papers.

## 9. Research Gap
While numerous studies have applied deep learning to the PlantVillage dataset, many focus solely on maximizing accuracy using extremely deep networks (like ResNet152 or DenseNet), which are computationally expensive and impractical for mobile or edge deployment. This project bridges the gap by providing a direct, controlled experimental comparison between a lightweight Custom CNN and a mobile-optimized architecture (MobileNetV2) under identical dataset conditions and training paradigms, highlighting the trade-offs between model complexity, accuracy, and deployment feasibility.

## 10. Dataset Description
The dataset used is the PlantVillage tomato subset containing **15,998 unique images** across 10 distinct categories (9 disease classes and 1 healthy class). 14 duplicate files were identified and eliminated during quality screening. The dataset was partitioned into a 70% Training set (11,194 images), 15% Validation set (2,400 images), and 15% Test set (2,404 images) using stratified sampling to guarantee identical class distribution across splits:

| Class Name | Total Unique | Train (70%) | Val (15%) | Test (15%) |
|---|---|---|---|---|
| `Tomato___Bacterial_spot` | 2,127 | 1,488 | 319 | 320 |
| `Tomato___Early_blight` | 1,000 | 700 | 150 | 150 |
| `Tomato___Late_blight` | 1,901 | 1,330 | 285 | 286 |
| `Tomato___Leaf_Mold` | 952 | 666 | 143 | 143 |
| `Tomato___Septoria_leaf_spot` | 1,771 | 1,239 | 266 | 266 |
| `Tomato___Spider_mites_Two-spotted_spider_mite` | 1,676 | 1,173 | 251 | 252 |
| `Tomato___Target_Spot` | 1,404 | 982 | 211 | 211 |
| `Tomato___Tomato_Yellow_Leaf_Curl_Virus` | 3,209 | 2,246 | 481 | 482 |
| `Tomato___Tomato_mosaic_virus` | 373 | 261 | 56 | 56 |
| `Tomato___healthy` | 1,585 | 1,109 | 238 | 238 |
| **Total** | **15,998** | **11,194** | **2,400** | **2,404** |

## 11. Data Preprocessing
To prepare the images for training, the following preprocessing steps are applied:
- **Resizing**: All images are resized to a uniform dimension of 224x224 pixels.
- **Normalization**: Pixel values are scaled from [0, 255] to [0.0, 1.0] by dividing by 255.0 to aid network convergence.
- **Data Splitting**: The dataset is divided into Training (70%), Validation (15%), and Test (15%) sets using stratified sampling to preserve class distribution.

## 12. Data Augmentation
To prevent overfitting and improve model generalization, the following on-the-fly data augmentation techniques are applied to the training set only:
- Horizontal flip
- Rotation (±15°)
- Zoom (±10%)
- Width and Height shift (±10%)
- Brightness variations (±10%)

## 13. Proposed Methodology
We propose a two-model approach to benchmark performance:
1. **Custom CNN**: A sequentially stacked convolutional neural network built from scratch.
2. **MobileNetV2**: A transfer learning approach utilizing a pre-trained MobileNetV2 model, fine-tuned on our dataset.

## 14. System Architecture
```text
Plant Leaf Image
       ↓
Image Acquisition (Upload/Webcam)
       ↓
Preprocessing (Resize, Normalize)
       ↓
Data Augmentation (Training Only)
       ↓
   ┌────────────────┐
   │                │
   ↓                ↓
Custom CNN    MobileNetV2
   ↓                ↓
Prediction     Prediction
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

## 15. Custom CNN Architecture
The Custom CNN is designed with the following layer-by-layer structure:
- **Block 1**: Conv2D(32) -> BatchNormalization -> ReLU -> MaxPooling2D
- **Block 2**: Conv2D(64) -> BatchNormalization -> ReLU -> MaxPooling2D
- **Block 3**: Conv2D(128) -> BatchNormalization -> ReLU -> MaxPooling2D
- **Block 4**: Conv2D(256) -> BatchNormalization -> ReLU -> MaxPooling2D
- **Global Average Pooling 2D**
- **Dense Layer 1**: 256 units -> Dropout(0.4)
- **Dense Layer 2**: 128 units -> Dropout(0.3)
- **Output Layer**: Dense(10) with Softmax activation

## 16. MobileNetV2 Architecture
We employ transfer learning using the MobileNetV2 architecture.
- **Base Model**: MobileNetV2 pre-trained on ImageNet, without the top classification layer.
- **Classification Head**: GlobalAveragePooling2D -> Dense(256, ReLU) -> Dropout(0.4) -> Dense(10, softmax).
- **Two-Stage Training**:
  - **Stage 1 (Feature Extraction)**: The base MobileNetV2 layers are frozen. Only the new classification head is trained.
  - **Stage 2 (Fine-tuning)**: The top 30 layers of the MobileNetV2 base are unfrozen and trained with a very low learning rate alongside the classification head to adapt the pre-trained features to the specific plant disease domain.

## 17. Training Methodology
- **Optimizer**: Adam
- **Loss Function**: Categorical Crossentropy
- **Callbacks**:
  - `EarlyStopping`: Halts training if validation loss does not improve for a set number of epochs.
  - `ModelCheckpoint`: Saves the best model weights based on validation accuracy.
  - `ReduceLROnPlateau`: Reduces the learning rate when validation loss plateaus.

## 18. Experimental Setup
- **Software**: Python 3.13.7, TensorFlow 2.20.0
- **Hardware**: CPU Execution (Intel/AMD multi-core processor)
- **Hyperparameters**:
  - Batch Size: 32
  - Target Image Size: 224x224
  - Initial Learning Rate: 0.001
  - Fine-tuning Learning Rate: 0.0001
  - Max Epochs: 50

## 19. Evaluation Metrics
The models are evaluated on a held-out test set using:
- **Accuracy**: Overall correctness of the model.
- **Precision**: Proportion of positive identifications that were actually correct.
- **Recall**: Proportion of actual positives that were identified correctly.
- **F1-Score**: Harmonic mean of Precision and Recall.
- **Confusion Matrix**: Visual representation of true vs. predicted classes to identify specific misclassifications.

## 20. Results
Both models were trained on 11,194 training images and evaluated on 2,404 untouched test images:

- **Custom CNN (From Scratch)**:
  - Epochs Completed: 15
  - Training Time: 2,280.96 seconds (~38.02 minutes)
  - Test Accuracy: **63.39%** (0.6339)
  - Macro Precision: **62.11%** (0.6211)
  - Macro Recall: **56.65%** (0.5665)
  - Macro F1-Score: **54.76%** (0.5476)

- **MobileNetV2 (Transfer Learning)**:
  - Epochs Completed: 10 (5 Stage 1 + 5 Stage 2)
  - Training Time: 542.21 seconds (~9.04 minutes)
  - Test Accuracy: **79.78%** (0.7978)
  - Macro Precision: **81.62%** (0.8162)
  - Macro Recall: **76.78%** (0.7678)
  - Macro F1-Score: **76.87%** (0.7687)

## 21. Model Comparison
The table below details the quantitative performance, complexity, and speed comparison between the two models on identical data splits:

| Metric | Custom CNN | MobileNetV2 | Difference / Advantage |
|---|---|---|---|
| **Test Accuracy** | 63.39% (0.6339) | **79.78% (0.7978)** | +16.39% for MobileNetV2 |
| **Macro Precision** | 62.11% (0.6211) | **81.62% (0.8162)** | +19.51% for MobileNetV2 |
| **Macro Recall** | 56.65% (0.5665) | **76.78% (0.7678)** | +20.13% for MobileNetV2 |
| **Macro F1-Score** | 54.76% (0.5476) | **76.87% (0.7687)** | +22.11% for MobileNetV2 |
| **Training Time (CPU)** | 2,280.96 s (~38.0 min) | **542.21 s (~9.0 min)** | MobileNetV2 is 4.2x faster |
| **Total Parameters** | **490,314** | 2,588,490 | Custom CNN is 5.3x smaller |

## 22. Demonstration
A Streamlit web application provides the user interface. It features:
- **Image Upload & Camera Capture**: Users can upload `.jpg`/`.png` images or capture photos via webcam.
- **Model Selection**: Users can choose between Custom CNN, MobileNetV2, or Compare Both Models.
- **Real-time Inference**: Displays predicted disease class, confidence score, and top-5 probability breakdown.
- **Grad-CAM Integration**: Visualizes the leaf activation regions that led to the prediction.
- **Preliminary Screening Disclaimer**: Explicitly informs users that output is an AI screening tool, not a replacement for expert botanical diagnosis.

## 23. Limitations
- **Controlled Environment Bias**: Models are trained on PlantVillage images taken under lab conditions with uniform backgrounds; field performance may vary under complex natural foliage backgrounds.
- **Crop Specificity**: Restricted to tomato leaf health categories (10 classes).
- **Visual Overlap**: Minor confusion observed between early-stage mite damage (`Spider_mites`) and clean leaves (`healthy`).

## 24. Future Scope
- **Field Dataset Fine-Tuning**: Incorporate field-acquired leaf imagery with variable backgrounds.
- **Multi-Crop Expansion**: Extend classification to potato, corn, apple, and grape leaf diseases.
- **Edge & Mobile Deployment**: Convert trained `.keras` models to TensorFlow Lite (`.tflite`) for offline mobile screening.

## 25. Conclusion
This project successfully designed, implemented, and benchmarked a Custom CNN and a MobileNetV2 transfer learning model for tomato leaf disease detection across 15,998 images. The experimental results demonstrate that MobileNetV2 significantly outperforms the Custom CNN in accuracy (79.78% vs 63.39%) and macro F1-score (76.87% vs 54.76%) while requiring **4.2x less training time** on CPU. The integrated Streamlit dashboard and Grad-CAM visual explanations demonstrate a complete, deployment-ready preliminary screening pipeline for precision agriculture.

## 26. References
1. Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in plant science*, 7, 1419.
2. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L. C. (2018). Mobilenetv2: Inverted residuals and linear bottlenecks. In *Proceedings of the IEEE conference on computer vision and pattern recognition* (pp. 4510-4520).
3. Ferentinos, K. P. (2018). Deep learning models for plant disease detection and diagnosis. *Computers and Electronics in Agriculture*, 145, 311-318.
4. Too, E. C., Yujian, L., Njuki, S., & Yingchun, L. (2019). A comparative study of fine-tuning deep learning models for plant disease identification. *Computers and Electronics in Agriculture*, 161, 272-279.
5. Agarwal, M., Singh, A., Arjaria, S., Sinha, A., & Gupta, S. (2020). ToLeD: Tomato Leaf Disease Detection using Convolution Neural Network. *Procedia Computer Science*, 167, 293-301.

---

### Team Member Roles
- **Member 1 (Dataset Collection & Preprocessing)**: Responsible for acquiring the PlantVillage dataset, structuring directories, implementing resizing, normalization, and data augmentation pipelines.
- **Member 2 (Custom CNN Development)**: Responsible for architecting, building, and training the Custom CNN model from scratch, including hyperparameter tuning.
- **Member 3 (MobileNetV2 & Transfer Learning)**: Responsible for implementing the transfer learning pipeline with MobileNetV2, handling the frozen/unfrozen training stages.
- **Member 4 (Evaluation, Comparison, UI & Documentation)**: Responsible for evaluating models on the test set, creating comparison metrics/graphs, building the Streamlit application, and compiling the final documentation.
