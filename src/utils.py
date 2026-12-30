import os
import sys
import random
from pathlib import Path

# Add project root to path for direct execution
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import tensorflow as tf
from src import config

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

def get_class_names(data_dir):
    data_path = Path(data_dir)
    if not data_path.exists():
        return config.CLASS_NAMES
    classes = sorted([d.name for d in data_path.iterdir() if d.is_dir()])
    return classes if classes else config.CLASS_NAMES

def load_trained_model(model_path):
    return tf.keras.models.load_model(model_path)

def get_disease_info(class_name):
    return config.DISEASE_INFO.get(class_name, "Information not available for this disease.")

def format_confidence(confidence):
    return f"{confidence * 100:.2f}%"

def ensure_dirs():
    dirs_to_create = [
        config.DATA_RAW_DIR,
        config.DATA_PROCESSED_DIR,
        config.MODELS_DIR,
        config.RESULTS_DIR
    ]
    for d in dirs_to_create:
        d.mkdir(parents=True, exist_ok=True)

def is_valid_image(path):
    try:
        p = Path(path)
        if not (p.is_file() and p.suffix.lower() in ['.jpg', '.jpeg', '.png'] and p.stat().st_size > 0):
            return False
        from PIL import Image
        with Image.open(p) as img:
            img.verify()
        return True
    except Exception:
        return False

def get_model_summary_string(model):
    stringlist = []
    model.summary(print_fn=lambda x: stringlist.append(x))
    return "\n".join(stringlist)
