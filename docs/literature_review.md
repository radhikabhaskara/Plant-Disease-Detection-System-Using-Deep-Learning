# Literature Review

This document summarizes real academic papers that serve as the foundational research for our Plant Disease Detection and Classification project.

## 1. Using Deep Learning for Image-Based Plant Disease Detection
- **Authors:** Mohanty, S. P., Hughes, D. P., & Salathé, M.
- **Year:** 2016
- **Venue:** Frontiers in Plant Science
- **Method:** Evaluated AlexNet and GoogLeNet architectures.
- **Dataset:** PlantVillage dataset (54,306 images of 14 crop species and 26 diseases).
- **Key Results:** Achieved an impressive 99.35% accuracy on a held-out test set using GoogLeNet.
- **Limitations/Gap:** The authors noted that performance dropped significantly when the model was tested on images taken under different conditions (e.g., field images) than the training data, highlighting the issue of dataset bias.

## 2. Deep learning models for plant disease detection and diagnosis
- **Authors:** Ferentinos, K. P.
- **Year:** 2018
- **Venue:** Computers and Electronics in Agriculture
- **Method:** Tested multiple CNN architectures including AlexNet, AlexNetOWTBn, GoogLeNet, Overfeat, and VGG.
- **Dataset:** An expanded version of PlantVillage containing 87,848 images across 58 distinct classes.
- **Key Results:** The VGG convolutional neural network achieved the highest success rate, reaching 99.53% accuracy.
- **Limitations/Gap:** The best-performing model (VGG) is extremely large and computationally heavy, making it difficult to deploy on mobile or edge devices without significant optimization.

## 3. A comparative study of fine-tuning deep learning models for plant disease identification
- **Authors:** Too, E. C., Yujian, L., Njuki, S., & Yingchun, L.
- **Year:** 2019
- **Venue:** Computers and Electronics in Agriculture
- **Method:** Compared various pre-trained models (VGG 16, Inception V4, ResNet with 50, 101, and 152 layers, and DenseNet) using transfer learning.
- **Dataset:** PlantVillage dataset (38 classes).
- **Key Results:** DenseNet performed the best, achieving a validation accuracy of 99.75% while having fewer parameters and requiring less computation time compared to ResNet and VGG.
- **Limitations/Gap:** While DenseNet is more efficient than VGG, there is still room for evaluating mobile-specific architectures (like MobileNet) that are explicitly designed for constrained environments.

## 4. ToLeD: Tomato Leaf Disease Detection using Convolution Neural Network
- **Authors:** Agarwal, M., Singh, A., Arjaria, S., Sinha, A., & Gupta, S.
- **Year:** 2020
- **Venue:** Procedia Computer Science
- **Method:** Proposed a custom Convolutional Neural Network architecture specifically for tomato leaf diseases.
- **Dataset:** PlantVillage dataset (Tomato subset, 10 classes).
- **Key Results:** The custom CNN achieved an accuracy of 91.2% to 98% depending on the specific class and split, demonstrating that models built from scratch can perform competitively without pre-training.
- **Limitations/Gap:** Did not provide a direct 1:1 comparison of their custom model against a standard, highly-optimized transfer learning model under the exact same experimental setup.

## 5. MobileNetV2: Inverted Residuals and Linear Bottlenecks
- **Authors:** Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L. C.
- **Year:** 2018
- **Venue:** CVPR 2018
- **Method:** Introduced the MobileNetV2 architecture featuring inverted residuals and linear bottlenecks.
- **Dataset:** ImageNet (Original pre-training), COCO (Object Detection).
- **Key Results:** Achieved state-of-the-art performance for mobile models, significantly reducing parameter count and MACs (multiply-accumulate operations) while maintaining high accuracy on ImageNet.
- **Limitations/Gap:** This is a general computer vision architecture paper; its specific efficacy and fine-tuning dynamics on domain-specific datasets like plant diseases require empirical validation.

---

## Research Gap

While the literature shows exceptional accuracy (often >99%) on the PlantVillage dataset using deep learning, the majority of comparative studies (e.g., Too et al., Ferentinos) focus on heavy architectures like VGG, ResNet, and DenseNet. On the other hand, papers proposing custom architectures (e.g., Agarwal et al.) often lack a direct, standardized comparison against modern, mobile-optimized transfer learning models.

**This project addresses this gap by:**
1. Providing a strict, 1:1 experimental comparison between a **Custom CNN built from scratch** and **MobileNetV2** (a state-of-the-art lightweight transfer learning model).
2. Training and evaluating both models under **identical dataset conditions, augmentations, and training paradigms**.
3. Highlighting the trade-offs in accuracy, parameter count, and deployment feasibility, specifically focusing on the 10 classes of tomato diseases.
