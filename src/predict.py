"""
Single-image prediction utilities for plant disease detection.
Supports file paths and numpy arrays (for webcam frames).
"""

import sys
from pathlib import Path

# Add project root to path for direct execution
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import tensorflow as tf

from src import config
from src.utils import load_trained_model, get_disease_info, format_confidence


def load_and_preprocess_image(image_input, img_size=None):
    """
    Load and preprocess an image from a file path, PIL Image, or numpy array.
    Returns a preprocessed numpy array with batch dimension: (1, H, W, 3).
    """
    if img_size is None:
        img_size = config.IMG_SIZE

    if hasattr(image_input, 'convert'):
        # Support PIL Image directly
        image_input = np.array(image_input.convert('RGB'))

    if isinstance(image_input, (str, Path)):
        path = str(image_input)
        if not Path(path).exists():
            raise FileNotFoundError(f"Image not found: {path}")
        img = tf.keras.utils.load_img(path, target_size=img_size)
        img_array = tf.keras.utils.img_to_array(img)
    elif isinstance(image_input, np.ndarray):
        # Strip alpha channel if 4 channels (RGBA)
        if len(image_input.shape) == 3 and image_input.shape[-1] == 4:
            image_input = image_input[..., :3]
        if len(image_input.shape) == 2:
            # Grayscale to RGB
            image_input = np.stack([image_input] * 3, axis=-1)
        if image_input.shape[:2] != img_size:
            img_array = tf.image.resize(image_input, img_size).numpy()
        else:
            img_array = image_input.astype('float32')
    else:
        raise ValueError("Input must be a file path (str/Path), PIL Image, or numpy array")

    # Normalize to [0, 1]
    if img_array.max() > 1.0:
        img_array = img_array / 255.0

    return np.expand_dims(img_array, axis=0)


def predict_single(model, image, class_names=None):
    """
    Predict disease class for a preprocessed image batch.

    Args:
        model: Trained Keras model
        image: Preprocessed numpy array with shape (1, H, W, 3)
        class_names: List of class names

    Returns:
        dict with 'class', 'confidence', 'all_predictions', 'is_healthy', 'disease_info'
    """
    if class_names is None:
        class_names = config.CLASS_NAMES

    # Dynamically ensure image matches model expected resolution
    if hasattr(model, 'input_shape') and model.input_shape:
        shape = model.input_shape
        if isinstance(shape, list):
            shape = shape[0]
        if len(shape) >= 3 and shape[1] is not None and shape[2] is not None:
            target_h, target_w = int(shape[1]), int(shape[2])
            if image.shape[1:3] != (target_h, target_w):
                image = tf.image.resize(image, (target_h, target_w)).numpy()

    predictions = model.predict(image, verbose=0)
    predicted_idx = int(np.argmax(predictions[0]))
    confidence = float(predictions[0][predicted_idx])
    predicted_class = class_names[predicted_idx]

    # Sort all predictions by confidence
    all_preds = {}
    for i, name in enumerate(class_names):
        all_preds[name] = float(predictions[0][i])
    all_preds = dict(sorted(all_preds.items(), key=lambda x: x[1], reverse=True))

    # Determine if healthy
    is_healthy = 'healthy' in predicted_class.lower()

    # Get disease info
    disease_info = get_disease_info(predicted_class)

    return {
        'class': predicted_class,
        'display_name': predicted_class.replace('Tomato___', '').replace('_', ' '),
        'confidence': confidence,
        'confidence_str': format_confidence(confidence),
        'all_predictions': all_preds,
        'is_healthy': is_healthy,
        'disease_info': disease_info,
        'crop': 'Tomato'
    }


def predict_with_model(image_input, model_name, models_dir=None, class_names=None):
    """
    Load a model by name and predict on an image.

    Args:
        image_input: File path or numpy array
        model_name: 'custom_cnn' or 'mobilenetv2'
        models_dir: Directory containing saved models
        class_names: List of class names

    Returns:
        Prediction dict from predict_single
    """
    if models_dir is None:
        models_dir = config.MODELS_DIR
    if class_names is None:
        class_names = config.CLASS_NAMES

    model_path = Path(models_dir) / f'{model_name}.keras'
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            f"Please train the model first: python -m src.train --model {model_name}"
        )

    model = load_trained_model(str(model_path))
    image = load_and_preprocess_image(image_input)
    result = predict_single(model, image, class_names)
    result['model_name'] = model_name
    return result


def predict_with_both(image_input, models_dir=None, class_names=None):
    """
    Predict with both models for comparison.

    Returns:
        dict with 'cnn' and 'mobilenet' prediction results
    """
    if models_dir is None:
        models_dir = config.MODELS_DIR
    if class_names is None:
        class_names = config.CLASS_NAMES

    results = {}

    try:
        cnn_pred = predict_with_model(image_input, 'custom_cnn', models_dir, class_names)
        cnn_pred['model_name'] = 'Custom CNN'
        results['cnn'] = cnn_pred
    except FileNotFoundError as e:
        results['cnn'] = {'error': str(e)}

    try:
        mob_pred = predict_with_model(image_input, 'mobilenetv2', models_dir, class_names)
        mob_pred['model_name'] = 'MobileNetV2'
        results['mobilenet'] = mob_pred
    except FileNotFoundError as e:
        results['mobilenet'] = {'error': str(e)}

    return results
