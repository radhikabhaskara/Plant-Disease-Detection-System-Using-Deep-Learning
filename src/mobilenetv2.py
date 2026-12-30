import sys
from pathlib import Path

# Add project root to path for direct execution
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from src import config

def build_mobilenetv2(num_classes=config.NUM_CLASSES, input_shape=(*config.IMG_SIZE, 3)):
    """
    Builds an optimized MobileNetV2 model for transfer learning with
    native ImageNet [-1, 1] normalization and label-smoothed loss.
    """
    base_model = MobileNetV2(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    
    # Freeze base model for initial transfer learning stage
    base_model.trainable = False
    
    inputs = tf.keras.Input(shape=input_shape)
    # Map input [0, 1] to [-1, 1] for ImageNet MobileNetV2
    x = layers.Rescaling(scale=2.0, offset=-1.0, name='mobilenet_rescale')(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(config.DROPOUT_RATE)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = models.Model(inputs, outputs, name='MobileNetV2_Transfer')
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.08),
        metrics=['accuracy']
    )
    
    return model

def unfreeze_top_layers(model, num_layers=30):
    """
    Unfreezes the top `num_layers` of the base model for gentle fine-tuning.
    Keeps BatchNormalization layers frozen to maintain stable running statistics.
    """
    base_model = None
    for layer in model.layers:
        if 'mobilenetv2' in layer.name.lower() or isinstance(layer, tf.keras.Model):
            base_model = layer
            break
            
    if base_model is None:
        raise ValueError("Could not find the MobileNetV2 base model.")
        
    # Unfreeze the base model
    base_model.trainable = True
    
    # Keep early feature layers frozen, fine-tune only high-level semantic layers
    for layer in base_model.layers[:-num_layers]:
        layer.trainable = False

    # Keep BatchNormalization layers frozen in the base model
    for layer in base_model.layers[-num_layers:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        
    # Compile with gentle learning rate and label smoothing
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.LEARNING_RATE_FINE_TUNE),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.08),
        metrics=['accuracy']
    )
    
    return model

def get_mobilenet_callbacks(model_path):
    """
    Returns callbacks for training the MobileNetV2 model.
    """
    return [
        EarlyStopping(
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            monitor='val_loss'
        ),
        ModelCheckpoint(
            filepath=model_path,
            save_best_only=True,
            monitor='val_accuracy',
            mode='max'
        ),
        ReduceLROnPlateau(
            patience=config.REDUCE_LR_PATIENCE,
            factor=0.5,
            monitor='val_loss',
            min_lr=1e-7
        )
    ]

def get_frozen_layer_info(model):
    """
    Returns information about frozen/trainable layers and parameters.
    """
    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            base_model = layer
            break

    if base_model:
        outer_layers = [l for l in model.layers if l != base_model]
        total_layers = len(outer_layers) + len(base_model.layers)
        outer_trainable = sum(1 for l in outer_layers if l.trainable)
        base_trainable = sum(1 for l in base_model.layers if l.trainable) if base_model.trainable else 0
        trainable_layers = outer_trainable + base_trainable
    else:
        total_layers = len(model.layers)
        trainable_layers = sum(1 for layer in model.layers if layer.trainable)

    frozen_layers = total_layers - trainable_layers
    total_params = int(model.count_params())
    trainable_params = int(sum(tf.keras.backend.count_params(w) for w in model.trainable_weights))

    return {
        'total_layers': total_layers,
        'frozen_layers': frozen_layers,
        'trainable_layers': trainable_layers,
        'total_params': total_params,
        'trainable_params': trainable_params
    }
