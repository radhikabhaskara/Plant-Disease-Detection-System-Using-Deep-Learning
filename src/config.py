import os
import pathlib

# Base directories
BASE_DIR = pathlib.Path(__file__).resolve().parent.parent
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

# Model hyperparameters
IMG_SIZE = (128, 128)
BATCH_SIZE = 64
EPOCHS_CNN = 10
EPOCHS_MOBILENET_STAGE1 = 5
EPOCHS_MOBILENET_STAGE2 = 5
LEARNING_RATE = 0.001
LEARNING_RATE_FINE_TUNE = 0.00003
DROPOUT_RATE = 0.4
NUM_CLASSES = 10

# Training configuration
RANDOM_SEED = 42
TEST_SPLIT = 0.15
VAL_SPLIT = 0.15
EARLY_STOPPING_PATIENCE = 6
REDUCE_LR_PATIENCE = 3

# Dataset specifics
CLASS_NAMES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites_Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy"
]

AUGMENTATION_CONFIG = {
    'rescale': 1./255,
    'rotation_range': 20,
    'width_shift_range': 0.1,
    'height_shift_range': 0.1,
    'shear_range': 0.1,
    'zoom_range': 0.1,
    'horizontal_flip': True,
    'vertical_flip': True,
    'fill_mode': 'nearest'
}

DISEASE_INFO = {
    "Tomato___Bacterial_spot": "Bacterial spot is caused by Xanthomonas species, leading to small, water-soaked spots on leaves.",
    "Tomato___Early_blight": "Early Blight is a common fungal disease that causes concentric rings on older leaves.",
    "Tomato___Late_blight": "Late blight is a highly destructive disease causing dark, irregular lesions on leaves and stems.",
    "Tomato___Leaf_Mold": "Leaf mold appears as pale green or yellow spots on the upper leaf surface.",
    "Tomato___Septoria_leaf_spot": "Septoria leaf spot causes numerous small, circular spots with dark borders and gray centers.",
    "Tomato___Spider_mites_Two-spotted_spider_mite": "Spider mites are tiny pests that cause stippling or yellowing of leaves.",
    "Tomato___Target_Spot": "Target spot features dark brown lesions with concentric rings, similar to early blight.",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "This virus is transmitted by whiteflies, causing severe stunting and leaf curling.",
    "Tomato___Tomato_mosaic_virus": "Tomato mosaic virus causes mottling, mosaic patterns, and distortion on leaves.",
    "Tomato___healthy": "Healthy tomato plant with no visible signs of disease."
}
