"""
Training orchestrator for plant disease detection models.

Usage:
    python -m src.train --model custom_cnn
    python -m src.train --model mobilenetv2
    python -m src.train --model all
    python -m src.train --model all --quick-test
"""

import argparse
import json
import time
import sys
from pathlib import Path

# Add project root to path for direct execution
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import tensorflow as tf

from src import config
from src.utils import set_seed, ensure_dirs, get_model_summary_string
from src.data_preprocessing import get_data_generators
from src.custom_cnn import build_custom_cnn, get_cnn_callbacks
from src.mobilenetv2 import (
    build_mobilenetv2, unfreeze_top_layers,
    get_mobilenet_callbacks, get_frozen_layer_info
)


def save_training_history(history_dict, path):
    """Save training history to JSON, converting numpy types to Python types."""
    serializable = {}
    for k, vals in history_dict.items():
        serializable[k] = [float(v) for v in vals]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f"  History saved to {path}")


def merge_histories(h1, h2):
    """Merge two Keras history dicts (Stage 1 + Stage 2)."""
    merged = {}
    for key in h1:
        merged[key] = list(h1[key]) + list(h2.get(key, []))
    return merged


def train_custom_cnn(train_gen, val_gen, epochs=None, quick_test=False):
    """Train the Custom CNN model."""
    if epochs is None:
        epochs = config.EPOCHS_CNN
    if quick_test:
        epochs = 2

    print("\n" + "=" * 60)
    print("TRAINING: Custom CNN")
    print("=" * 60)

    model = build_custom_cnn()
    print(f"\nModel: {model.name}")
    print(f"Total parameters: {model.count_params():,}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {config.BATCH_SIZE}")
    print(f"Learning rate: {config.LEARNING_RATE}")
    model.summary()

    model_path = str(config.MODELS_DIR / 'custom_cnn.keras')
    callbacks = get_cnn_callbacks(model_path)

    steps_per_epoch = 2 if quick_test else None
    validation_steps = 2 if quick_test else None

    start_time = time.time()
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
        callbacks=callbacks,
        verbose=1
    )
    training_time = time.time() - start_time

    # Save history
    history_path = config.RESULTS_DIR / 'metrics' / 'cnn_history.json'
    save_training_history(history.history, history_path)

    print(f"\nCustom CNN training completed in {training_time:.1f} seconds")
    print(f"Best val_accuracy: {max(history.history['val_accuracy']):.4f}")
    print(f"Model saved to: {model_path}")

    return model, history.history, training_time


def train_mobilenetv2(train_gen, val_gen, epochs_s1=None, epochs_s2=None, quick_test=False):
    """Train MobileNetV2 with two-stage transfer learning."""
    if epochs_s1 is None:
        epochs_s1 = config.EPOCHS_MOBILENET_STAGE1
    if epochs_s2 is None:
        epochs_s2 = config.EPOCHS_MOBILENET_STAGE2
    if quick_test:
        epochs_s1 = 1
        epochs_s2 = 1

    steps_per_epoch = 2 if quick_test else None
    validation_steps = 2 if quick_test else None

    print("\n" + "=" * 60)
    print("TRAINING: MobileNetV2 Transfer Learning")
    print("=" * 60)

    model = build_mobilenetv2()
    info = get_frozen_layer_info(model)
    print(f"\nModel: {model.name}")
    print(f"Total parameters: {info['total_params']:,}")
    print(f"Trainable parameters (Stage 1): {info['trainable_params']:,}")
    print(f"Frozen layers: {info['frozen_layers']}")
    model.summary()

    model_path = str(config.MODELS_DIR / 'mobilenetv2.keras')
    callbacks = get_mobilenet_callbacks(model_path)

    start_time = time.time()

    # Stage 1: Feature extraction (frozen base)
    print(f"\n--- Stage 1: Feature Extraction ({epochs_s1} epochs) ---")
    print("Base model layers: FROZEN")
    history1 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs_s1,
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
        callbacks=callbacks,
        verbose=1
    )

    # Stage 2: Fine-tuning (unfreeze top layers)
    print(f"\n--- Stage 2: Fine-tuning ({epochs_s2} epochs) ---")
    model = unfreeze_top_layers(model, num_layers=30)
    info2 = get_frozen_layer_info(model)
    print(f"Trainable parameters (Stage 2): {info2['trainable_params']:,}")
    print(f"Learning rate: {config.LEARNING_RATE_FINE_TUNE}")

    callbacks_s2 = get_mobilenet_callbacks(model_path)

    history2 = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs_s2,
        steps_per_epoch=steps_per_epoch,
        validation_steps=validation_steps,
        callbacks=callbacks_s2,
        verbose=1
    )

    training_time = time.time() - start_time

    # Merge histories from both stages
    merged_history = merge_histories(history1.history, history2.history)

    # Save history
    history_path = config.RESULTS_DIR / 'metrics' / 'mobilenet_history.json'
    save_training_history(merged_history, history_path)

    print(f"\nMobileNetV2 training completed in {training_time:.1f} seconds")
    print(f"Best val_accuracy: {max(merged_history['val_accuracy']):.4f}")
    print(f"Model saved to: {model_path}")

    return model, merged_history, training_time


def main():
    parser = argparse.ArgumentParser(
        description="Train plant disease detection models"
    )
    parser.add_argument(
        '--model',
        choices=['custom_cnn', 'mobilenetv2', 'all'],
        required=True,
        help="Which model(s) to train"
    )
    parser.add_argument(
        '--quick-test',
        action='store_true',
        help="Run quick test with minimal epochs"
    )
    args = parser.parse_args()

    # Setup
    set_seed(config.RANDOM_SEED)
    ensure_dirs()

    # Verify processed data exists
    train_dir = config.DATA_PROCESSED_DIR / 'train'
    if not train_dir.exists():
        print("ERROR: Processed data not found at:", config.DATA_PROCESSED_DIR)
        print("\nPlease run dataset preparation first:")
        print("  python download_dataset.py")
        print("\nOr if you already have data in data/raw/, run:")
        print('  python -c "from src.data_preprocessing import create_data_splits; '
              'from src import config; '
              'create_data_splits(config.DATA_RAW_DIR, config.DATA_PROCESSED_DIR)"')
        sys.exit(1)

    from src.data_preprocessing import get_data_generators, get_tf_datasets

    # Load data generators (same for both models)
    print("\nLoading tf.data datasets (optimized for CPU)...")
    train_gen, val_gen, test_gen = get_tf_datasets(config.DATA_PROCESSED_DIR)
    print(f"Dataset pipeline initialized with BATCH_SIZE={config.BATCH_SIZE}")

    training_times = {}

    if args.model in ['custom_cnn', 'all']:
        model, history, t = train_custom_cnn(
            train_gen, val_gen, quick_test=args.quick_test
        )
        training_times['custom_cnn'] = round(t, 2)

    if args.model in ['mobilenetv2', 'all']:
        model, history, t = train_mobilenetv2(
            train_gen, val_gen, quick_test=args.quick_test
        )
        training_times['mobilenetv2'] = round(t, 2)

    # Save training times
    times_path = config.RESULTS_DIR / 'metrics' / 'training_time.json'
    # Load existing times if available (in case training one model at a time)
    existing_times = {}
    if times_path.exists():
        with open(times_path, 'r') as f:
            existing_times = json.load(f)
    existing_times.update(training_times)
    with open(times_path, 'w') as f:
        json.dump(existing_times, f, indent=2)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    for name, t in training_times.items():
        print(f"  {name}: {t:.1f} seconds")
    print(f"\nResults saved to: {config.RESULTS_DIR / 'metrics'}")
    print(f"Models saved to: {config.MODELS_DIR}")


if __name__ == '__main__':
    main()
