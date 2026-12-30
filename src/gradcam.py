"""
Grad-CAM (Gradient-weighted Class Activation Mapping) visualization.
Generates heatmaps showing which regions of the leaf image
influenced the model's prediction.
"""

import sys
from pathlib import Path

# Add project root to path for direct execution
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import tensorflow as tf
import cv2

from src import config
from src.predict import load_and_preprocess_image, predict_single


def _find_last_conv_layer(model):
    """
    Find the last convolutional layer in a model.
    Handles both flat models and nested models (e.g., MobileNetV2 wrapper).
    """
    # First try direct layers
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name, model
        # For nested models (like MobileNetV2 wrapped in a functional model)
        if isinstance(layer, tf.keras.Model):
            for sub_layer in reversed(layer.layers):
                if isinstance(sub_layer, tf.keras.layers.Conv2D):
                    return sub_layer.name, layer
    return None, None


def make_gradcam_heatmap(model, img_array, pred_index=None, last_conv_layer_name=None):
    """
    Generate a Grad-CAM heatmap for a given image and model.
    Handles both flat architectures (Custom CNN) and nested base models (MobileNetV2).

    Args:
        model: Trained Keras model
        img_array: Preprocessed image array with batch dimension (1, H, W, 3)
        pred_index: Class index to generate heatmap for (None = predicted class)
        last_conv_layer_name: Name of the last conv layer (auto-detected if None)

    Returns:
        heatmap: Numpy array (H, W) with values in [0, 1], or None on failure
    """
    try:
        # Find base model if nested
        base_model = None
        for layer in model.layers:
            if isinstance(layer, tf.keras.Model):
                base_model = layer
                break

        if base_model is None:
            # Flat model (e.g. Custom CNN)
            if last_conv_layer_name is None:
                last_conv_layer_name, _ = _find_last_conv_layer(model)
            if last_conv_layer_name is None:
                print("WARNING: Could not find Conv2D layer in flat model.")
                return None

            last_conv_layer = model.get_layer(last_conv_layer_name)
            grad_model = tf.keras.Model(
                inputs=model.input,
                outputs=[last_conv_layer.output, model.output]
            )

            with tf.GradientTape() as tape:
                conv_outputs, predictions = grad_model(img_array)
                if pred_index is None:
                    pred_index = tf.argmax(predictions[0])
                class_output = predictions[:, pred_index]

            grads = tape.gradient(class_output, conv_outputs)

        else:
            # Nested model (e.g. MobileNetV2 base)
            base_idx = model.layers.index(base_model)
            if last_conv_layer_name is None:
                for sub_layer in reversed(base_model.layers):
                    if isinstance(sub_layer, tf.keras.layers.Conv2D):
                        last_conv_layer_name = sub_layer.name
                        break

            if last_conv_layer_name is None:
                print("WARNING: Could not find Conv2D layer in nested base model.")
                return None

            last_conv_layer = base_model.get_layer(last_conv_layer_name)
            base_grad_model = tf.keras.Model(
                inputs=base_model.input,
                outputs=[last_conv_layer.output, base_model.output]
            )

            # Record gradients through base_grad_model + classification head
            with tf.GradientTape() as tape:
                # 1. Apply pre-base layers (e.g., mobilenet_rescale) to image input
                x = img_array
                for layer in model.layers[:base_idx]:
                    if not isinstance(layer, tf.keras.layers.InputLayer):
                        x = layer(x)

                # 2. Forward through base_grad_model
                conv_outputs, base_output = base_grad_model(x)
                tape.watch(conv_outputs)

                # 3. Feed base output through classification head layers (post-base only)
                x = base_output
                for layer in model.layers[base_idx + 1:]:
                    x = layer(x)
                predictions = x

                if pred_index is None:
                    pred_index = tf.argmax(predictions[0])
                class_output = predictions[:, pred_index]

            grads = tape.gradient(class_output, conv_outputs)

        if grads is None:
            print("WARNING: Gradients were None during Grad-CAM backprop.")
            return None

        # Global average pooling of gradients
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        # Weight the conv outputs by the gradients
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)

        # ReLU and normalize
        heatmap = tf.maximum(heatmap, 0)
        max_val = tf.math.reduce_max(heatmap)
        if max_val > 0:
            heatmap = heatmap / max_val
        return heatmap.numpy()

    except Exception as e:
        print(f"WARNING: Grad-CAM failed: {e}")
        return None


def apply_gradcam_overlay(original_img, heatmap, alpha=0.4):
    """
    Apply Grad-CAM heatmap as an overlay on the original image.

    Args:
        original_img: Original image as numpy array (H, W, 3), uint8 or float
        heatmap: Grad-CAM heatmap (H, W), values in [0, 1]
        alpha: Overlay transparency

    Returns:
        overlay: Blended image as uint8 numpy array (H, W, 3)
    """
    try:
        # Ensure original is uint8
        if original_img.dtype != np.uint8:
            if original_img.max() <= 1.0:
                original_img = (original_img * 255).astype(np.uint8)
            else:
                original_img = original_img.astype(np.uint8)

        # Resize heatmap to match original image
        heatmap_resized = cv2.resize(heatmap, (original_img.shape[1], original_img.shape[0]))

        # Convert to uint8
        heatmap_uint8 = np.uint8(255 * heatmap_resized)

        # Apply colormap
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

        # Blend
        overlay = cv2.addWeighted(original_img, 1 - alpha, heatmap_colored, alpha, 0)

        return overlay, heatmap_colored

    except Exception as e:
        print(f"WARNING: Grad-CAM overlay failed: {e}")
        return None, None


def generate_gradcam_visualization(model, image_input, class_names=None, save_path=None):
    """
    Generate complete Grad-CAM visualization for an image.

    Args:
        model: Trained Keras model
        image_input: File path or numpy array
        class_names: List of class names
        save_path: Optional path to save the visualization

    Returns:
        tuple: (original_img, heatmap_colored, overlay, predicted_class)
        All images as uint8 numpy arrays. Returns (None, None, None, None) on failure.
    """
    if class_names is None:
        class_names = config.CLASS_NAMES

    try:
        # Determine model input resolution
        target_size = config.IMG_SIZE
        if hasattr(model, 'input_shape') and model.input_shape and len(model.input_shape) >= 3:
            h, w = model.input_shape[1], model.input_shape[2]
            if h is not None and w is not None:
                target_size = (int(h), int(w))

        # Preprocess image
        preprocessed = load_and_preprocess_image(image_input, img_size=target_size)

        # Get prediction
        prediction = predict_single(model, preprocessed, class_names)
        predicted_class = prediction['class']

        # Get original image for display
        if isinstance(image_input, (str, Path)):
            original_img = tf.keras.utils.load_img(
                str(image_input), target_size=target_size
            )
            original_img = np.array(original_img)
        elif hasattr(image_input, 'convert'):  # PIL Image
            original_img = np.array(image_input.convert('RGB').resize(target_size))
        elif isinstance(image_input, np.ndarray):
            if image_input.max() <= 1.0:
                original_img = (image_input * 255).astype(np.uint8)
            else:
                original_img = image_input.astype(np.uint8)
            if original_img.shape[:2] != target_size:
                original_img = cv2.resize(original_img, target_size)
        else:
            original_img = (preprocessed[0] * 255).astype(np.uint8)

        # Generate heatmap
        heatmap = make_gradcam_heatmap(model, preprocessed)
        if heatmap is None:
            return original_img, None, None, predicted_class

        # Apply overlay
        overlay, heatmap_colored = apply_gradcam_overlay(original_img, heatmap)

        # Save if requested
        if save_path and overlay is not None:
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            axes[0].imshow(original_img)
            axes[0].set_title('Original')
            axes[0].axis('off')
            axes[1].imshow(heatmap_colored)
            axes[1].set_title('Grad-CAM Heatmap')
            axes[1].axis('off')
            axes[2].imshow(overlay)
            axes[2].set_title(f'Overlay — {predicted_class.replace("Tomato___", "")}')
            axes[2].axis('off')
            plt.tight_layout()
            plt.savefig(save_path, dpi=150)
            plt.close()

        return original_img, heatmap_colored, overlay, predicted_class

    except Exception as e:
        print(f"WARNING: Grad-CAM visualization failed: {e}")
        return None, None, None, None
