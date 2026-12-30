import sys
from pathlib import Path

# Add project root to path for direct execution
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from src import config

def _residual_conv_block(x, filters, kernel_size=(3, 3)):
    """Dual-convolution block with shortcut connection and batch normalization."""
    # Projection shortcut if channel dimensions change
    if x.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, (1, 1), padding='same', use_bias=False)(x)
        shortcut = layers.BatchNormalization()(shortcut)
    else:
        shortcut = x

    y = layers.Conv2D(filters, kernel_size, padding='same', use_bias=False)(x)
    y = layers.BatchNormalization()(y)
    y = layers.Activation('relu')(y)

    y = layers.Conv2D(filters, kernel_size, padding='same', use_bias=False)(y)
    y = layers.BatchNormalization()(y)

    out = layers.add([shortcut, y])
    out = layers.Activation('relu')(out)
    out = layers.MaxPooling2D((2, 2))(out)
    return out


def build_custom_cnn(num_classes=config.NUM_CLASSES, input_shape=(*config.IMG_SIZE, 3)):
    """
    Builds a high-accuracy modern Custom CNN with residual dual-conv blocks.
    """
    inputs = tf.keras.Input(shape=input_shape)

    # 4 Progressive Residual Feature Stages
    x = _residual_conv_block(inputs, 32)
    x = _residual_conv_block(x, 64)
    x = _residual_conv_block(x, 128)
    x = _residual_conv_block(x, 256)

    # Classification Head with Global Average Pooling
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(config.DROPOUT_RATE)(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = models.Model(inputs=inputs, outputs=outputs, name='Custom_Plant_ResCNN')

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.05),
        metrics=['accuracy']
    )

    return model


def get_cnn_callbacks(model_path):
    """
    Returns callbacks for training the CNN model.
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
            min_lr=1e-6
        )
    ]
