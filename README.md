# 🌱 Plant Disease Detection Using Deep Learning

## 📌 Project Overview

Plant Disease Detection is a deep learning-based image classification project designed to identify plant diseases from leaf images.

The system uses image processing and deep learning techniques to classify leaf images into different disease categories. It implements two approaches: a Custom Convolutional Neural Network (CNN) and Transfer Learning using MobileNetV2.

The main objective is to support early disease identification and contribute to smarter agricultural practices.

## 🎯 Project Objectives

- Detect plant diseases using leaf images.
- Apply deep learning techniques for image classification.
- Develop and compare Custom CNN and MobileNetV2 models.
- Evaluate model performance using test data.
- Explore automated plant disease identification.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Deep Learning:** TensorFlow, Keras
- **Models:** Custom CNN, MobileNetV2
- **Data Processing:** NumPy, Pandas
- **Visualization:** Matplotlib
- **Development Tools:** Jupyter Notebook, VS Code

## 📊 Dataset Information

- Total images: 15,998
- Number of classes: 10
- Duplicate images removed: 14
- Training data: 70%
- Validation data: 15%
- Testing data: 15%

## 🧠 Deep Learning Models

### 1. Custom CNN

A Convolutional Neural Network developed to automatically extract image features and classify plant leaf diseases.

### 2. MobileNetV2

A pre-trained deep learning architecture implemented using Transfer Learning to improve image classification performance.

## 📈 Model Performance

The two models were evaluated using the test dataset.

| Model | Test Accuracy |
|---|---:|
| Custom CNN | 73.00% |
| MobileNetV2 | 76.66% |

**Result:** MobileNetV2 achieved the highest test accuracy of 76.66%, outperforming the Custom CNN model by 3.66 percentage points.

## ⚙️ Project Workflow

1. Dataset collection and preparation.
2. Image preprocessing.
3. Duplicate image removal.
4. Dataset splitting into training, validation and testing sets.
5. Custom CNN model development.
6. MobileNetV2 transfer learning.
7. Model training and evaluation.
8. Performance comparison.

## 📁 Project Structure

```text
Plant-Disease-Detection/
│
├── app/
├── data/
├── docs/
├── models/
├── notebooks/
├── results/
├── src/
│
├── download_dataset.py
├── test_phase4.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 🚀 Installation and Setup

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the project directory

```bash
cd Plant-Disease-Detection
```

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

### Step 4: Activate the virtual environment

For Windows:

```bash
venv\Scripts\activate
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

## ⭐ Key Features

- Image-based plant disease classification.
- Deep learning-based image analysis.
- Custom CNN implementation.
- Transfer Learning using MobileNetV2.
- Model evaluation and performance comparison.
- Automated disease identification from leaf images.

## 🔮 Future Enhancements

- Expand the dataset with additional plant species and disease categories.
- Improve model classification accuracy.
- Integrate Grad-CAM for model explainability.
- Develop a user-friendly web application.
- Explore real-time plant disease detection.

## 👩‍💻 Author

**Radhika Bhaskar**

Computer Science Engineering – Data Science

## 📄 License

This project is developed for educational and research purposes.
