"""
Model evaluation and comparison for plant disease detection.

Usage:
    python -m src.evaluate
"""

import json
import sys
from pathlib import Path

# Add project root to path for direct execution
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, precision_score, recall_score, f1_score
)

import tensorflow as tf

from src import config
from src.utils import load_trained_model
from src.data_preprocessing import get_data_generators, get_tf_datasets


def load_training_history(path):
    """Load training history from JSON file."""
    with open(path, 'r') as f:
        return json.load(f)


def evaluate_single_model(model, test_data, class_names):
    """
    Evaluate a single model on the test set.
    Supports both tf.data.Dataset and DirectoryIterator.
    Returns a metrics dict with all evaluation results.
    ALL values come from actual model prediction — nothing is hardcoded.
    """
    if isinstance(test_data, tf.data.Dataset):
        y_true_list = []
        for _, y_b in test_data:
            y_true_list.append(np.argmax(y_b.numpy(), axis=1))
        y_true = np.concatenate(y_true_list)
        predictions = model.predict(test_data, verbose=1)
        y_pred = np.argmax(predictions, axis=1)
    else:
        # Reset generator to ensure we start from the beginning
        test_data.reset()
        predictions = model.predict(test_data, verbose=1)
        y_pred = np.argmax(predictions, axis=1)
        y_true = np.array(test_data.classes)

    # Ensure lengths match
    min_len = min(len(y_true), len(y_pred))
    y_pred = y_pred[:min_len]
    y_true = y_true[:min_len]

    # Compute metrics
    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, average='macro', zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, average='macro', zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average='macro', zero_division=0))

    # Per-class metrics
    prec_per_class = precision_score(y_true, y_pred, average=None, zero_division=0).tolist()
    rec_per_class = recall_score(y_true, y_pred, average=None, zero_division=0).tolist()
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0).tolist()

    # Classification report as string
    report_str = classification_report(
        y_true, y_pred,
        target_names=[c.replace('Tomato___', '') for c in class_names],
        zero_division=0
    )

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred).tolist()

    metrics = {
        'accuracy': acc,
        'precision_macro': prec_macro,
        'recall_macro': rec_macro,
        'f1_macro': f1_macro,
        'precision_per_class': prec_per_class,
        'recall_per_class': rec_per_class,
        'f1_per_class': f1_per_class,
        'classification_report': report_str,
        'confusion_matrix': cm,
        'class_names': class_names,
        'total_params': int(model.count_params()),
        'num_test_samples': int(len(y_true))
    }

    return metrics


def plot_training_history(history_dict, model_name, save_dir):
    """Plot training/validation accuracy and loss curves."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    epochs = range(1, len(history_dict['accuracy']) + 1)

    # Accuracy plot
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history_dict['accuracy'], 'b-o', label='Training Accuracy', markersize=3)
    plt.plot(epochs, history_dict['val_accuracy'], 'r-o', label='Validation Accuracy', markersize=3)
    plt.title(f'{model_name} — Training & Validation Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    acc_name = model_name.lower().replace(' ', '_').replace('mobilenetv2', 'mobilenet')
    if 'cnn' in acc_name.lower() and 'mobile' not in acc_name.lower():
        acc_name = 'cnn'
    elif 'mobile' in acc_name.lower():
        acc_name = 'mobilenet'

    plt.savefig(save_dir / f'{acc_name}_accuracy.png', dpi=150)
    plt.close()

    # Loss plot
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, history_dict['loss'], 'b-o', label='Training Loss', markersize=3)
    plt.plot(epochs, history_dict['val_loss'], 'r-o', label='Validation Loss', markersize=3)
    plt.title(f'{model_name} — Training & Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_dir / f'{acc_name}_loss.png', dpi=150)
    plt.close()

    print(f"  Saved {acc_name}_accuracy.png and {acc_name}_loss.png")


def plot_confusion_matrix(cm, class_names, model_name, save_path):
    """Plot confusion matrix as a seaborn heatmap."""
    # Shorten class names for readability
    short_names = [c.replace('Tomato___', '').replace('_', ' ') for c in class_names]

    plt.figure(figsize=(12, 10))
    sns.heatmap(
        np.array(cm), annot=True, fmt='d', cmap='Blues',
        xticklabels=short_names, yticklabels=short_names
    )
    plt.title(f'{model_name} — Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved confusion matrix: {save_path}")


def compare_models(cnn_metrics, mobilenet_metrics, save_dir):
    """Generate comparison visualizations."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    metrics_to_compare = ['accuracy', 'precision_macro', 'recall_macro', 'f1_macro']
    labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']

    cnn_vals = [cnn_metrics[m] for m in metrics_to_compare]
    mob_vals = [mobilenet_metrics[m] for m in metrics_to_compare]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 7))
    bars1 = ax.bar(x - width / 2, cnn_vals, width, label='Custom CNN', color='#2196F3')
    bars2 = ax.bar(x + width / 2, mob_vals, width, label='MobileNetV2', color='#4CAF50')

    ax.set_ylabel('Score')
    ax.set_title('Model Comparison — Custom CNN vs MobileNetV2')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)

    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom',
                    fontsize=9)
    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}', xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom',
                    fontsize=9)

    plt.tight_layout()
    plt.savefig(save_dir / 'model_comparison.png', dpi=150)
    plt.close()
    print(f"  Saved model_comparison.png")


def generate_comparison_table(cnn_metrics, mobilenet_metrics, training_times=None):
    """Generate a comparison table dict."""
    table = {
        'metrics': ['Accuracy', 'Precision (Macro)', 'Recall (Macro)', 'F1-Score (Macro)',
                     'Total Parameters'],
        'custom_cnn': [
            cnn_metrics['accuracy'],
            cnn_metrics['precision_macro'],
            cnn_metrics['recall_macro'],
            cnn_metrics['f1_macro'],
            cnn_metrics['total_params']
        ],
        'mobilenetv2': [
            mobilenet_metrics['accuracy'],
            mobilenet_metrics['precision_macro'],
            mobilenet_metrics['recall_macro'],
            mobilenet_metrics['f1_macro'],
            mobilenet_metrics['total_params']
        ]
    }

    if training_times:
        table['metrics'].append('Training Time (seconds)')
        table['custom_cnn'].append(training_times.get('custom_cnn', 'N/A'))
        table['mobilenetv2'].append(training_times.get('mobilenetv2', 'N/A'))

    # Generate factual analysis
    acc_diff = mobilenet_metrics['accuracy'] - cnn_metrics['accuracy']
    f1_diff = mobilenet_metrics['f1_macro'] - cnn_metrics['f1_macro']

    analysis = []
    if acc_diff > 0:
        analysis.append(f"MobileNetV2 achieved higher test accuracy ({mobilenet_metrics['accuracy']:.4f}) "
                        f"compared to Custom CNN ({cnn_metrics['accuracy']:.4f}), "
                        f"a difference of {abs(acc_diff):.4f}.")
    elif acc_diff < 0:
        analysis.append(f"Custom CNN achieved higher test accuracy ({cnn_metrics['accuracy']:.4f}) "
                        f"compared to MobileNetV2 ({mobilenet_metrics['accuracy']:.4f}), "
                        f"a difference of {abs(acc_diff):.4f}.")
    else:
        analysis.append(f"Both models achieved the same test accuracy ({cnn_metrics['accuracy']:.4f}).")

    if f1_diff > 0:
        analysis.append(f"MobileNetV2 achieved higher macro F1-score ({mobilenet_metrics['f1_macro']:.4f}) "
                        f"compared to Custom CNN ({cnn_metrics['f1_macro']:.4f}).")
    elif f1_diff < 0:
        analysis.append(f"Custom CNN achieved higher macro F1-score ({cnn_metrics['f1_macro']:.4f}) "
                        f"compared to MobileNetV2 ({mobilenet_metrics['f1_macro']:.4f}).")

    param_diff = mobilenet_metrics['total_params'] - cnn_metrics['total_params']
    analysis.append(f"MobileNetV2 has {mobilenet_metrics['total_params']:,} parameters while "
                    f"Custom CNN has {cnn_metrics['total_params']:,} parameters.")

    if training_times:
        cnn_t = training_times.get('custom_cnn')
        mob_t = training_times.get('mobilenetv2')
        if cnn_t and mob_t:
            if cnn_t < mob_t:
                analysis.append(f"Custom CNN trained faster ({cnn_t:.1f}s) than MobileNetV2 ({mob_t:.1f}s).")
            else:
                analysis.append(f"MobileNetV2 trained faster ({mob_t:.1f}s) than Custom CNN ({cnn_t:.1f}s).")

    table['analysis'] = analysis

    return table


def get_model_input_size(model):
    """Safely extract input (height, width) from model.input_shape."""
    if hasattr(model, 'input_shape') and model.input_shape:
        shape = model.input_shape
        if isinstance(shape, list):
            shape = shape[0]
        if len(shape) >= 3 and shape[1] is not None and shape[2] is not None:
            return (int(shape[1]), int(shape[2]))
    return config.IMG_SIZE


def main():
    """Run full evaluation and comparison pipeline."""
    print("=" * 60)
    print("MODEL EVALUATION AND COMPARISON")
    print("=" * 60)

    # Check that models exist
    cnn_path = config.MODELS_DIR / 'custom_cnn.keras'
    mobilenet_path = config.MODELS_DIR / 'mobilenetv2.keras'

    if not cnn_path.exists():
        print(f"ERROR: Custom CNN model not found at {cnn_path}")
        print("Train the model first: python -m src.train --model custom_cnn")
        sys.exit(1)
    if not mobilenet_path.exists():
        print(f"ERROR: MobileNetV2 model not found at {mobilenet_path}")
        print("Train the model first: python -m src.train --model mobilenetv2")
        sys.exit(1)

    # Load test data (using tf.data pipeline matching training & inference)
    print("\nLoading test data...")
    class_names = config.CLASS_NAMES
    print(f"Classes: {len(class_names)}")

    # ---- Evaluate Custom CNN ----
    print("\n" + "-" * 40)
    print("Evaluating Custom CNN...")
    print("-" * 40)
    cnn_model = load_trained_model(str(cnn_path))
    cnn_size = get_model_input_size(cnn_model)
    _, _, test_ds_cnn = get_tf_datasets(config.DATA_PROCESSED_DIR, img_size=cnn_size)
    cnn_metrics = evaluate_single_model(cnn_model, test_ds_cnn, class_names)
    print(f"  Accuracy:  {cnn_metrics['accuracy']:.4f}")
    print(f"  Precision: {cnn_metrics['precision_macro']:.4f}")
    print(f"  Recall:    {cnn_metrics['recall_macro']:.4f}")
    print(f"  F1-Score:  {cnn_metrics['f1_macro']:.4f}")
    print(f"\n{cnn_metrics['classification_report']}")

    # Save CNN metrics
    metrics_dir = config.RESULTS_DIR / 'metrics'
    metrics_dir.mkdir(parents=True, exist_ok=True)
    cnn_metrics_save = {k: v for k, v in cnn_metrics.items() if k != 'classification_report'}
    cnn_metrics_save['classification_report_text'] = cnn_metrics['classification_report']
    with open(metrics_dir / 'cnn_metrics.json', 'w') as f:
        json.dump(cnn_metrics_save, f, indent=2)

    # ---- Evaluate MobileNetV2 ----
    print("\n" + "-" * 40)
    print("Evaluating MobileNetV2...")
    print("-" * 40)
    mobilenet_model = load_trained_model(str(mobilenet_path))
    mob_size = get_model_input_size(mobilenet_model)
    _, _, test_ds_mob = get_tf_datasets(config.DATA_PROCESSED_DIR, img_size=mob_size)
    mobilenet_metrics = evaluate_single_model(mobilenet_model, test_ds_mob, class_names)
    print(f"  Accuracy:  {mobilenet_metrics['accuracy']:.4f}")
    print(f"  Precision: {mobilenet_metrics['precision_macro']:.4f}")
    print(f"  Recall:    {mobilenet_metrics['recall_macro']:.4f}")
    print(f"  F1-Score:  {mobilenet_metrics['f1_macro']:.4f}")
    print(f"\n{mobilenet_metrics['classification_report']}")

    # Save MobileNetV2 metrics
    mob_metrics_save = {k: v for k, v in mobilenet_metrics.items() if k != 'classification_report'}
    mob_metrics_save['classification_report_text'] = mobilenet_metrics['classification_report']
    with open(metrics_dir / 'mobilenet_metrics.json', 'w') as f:
        json.dump(mob_metrics_save, f, indent=2)

    # ---- Generate Plots ----
    print("\nGenerating plots...")
    plots_dir = config.RESULTS_DIR / 'plots'

    # Training history plots
    cnn_hist_path = metrics_dir / 'cnn_history.json'
    mob_hist_path = metrics_dir / 'mobilenet_history.json'

    if cnn_hist_path.exists():
        cnn_history = load_training_history(cnn_hist_path)
        plot_training_history(cnn_history, 'Custom CNN', plots_dir)
    else:
        print("  WARNING: CNN history not found, skipping training curves")

    if mob_hist_path.exists():
        mob_history = load_training_history(mob_hist_path)
        plot_training_history(mob_history, 'MobileNetV2', plots_dir)
    else:
        print("  WARNING: MobileNetV2 history not found, skipping training curves")

    # Confusion matrices
    cm_dir = config.RESULTS_DIR / 'confusion_matrices'
    cm_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(
        cnn_metrics['confusion_matrix'], class_names,
        'Custom CNN', cm_dir / 'cnn_confusion_matrix.png'
    )
    plot_confusion_matrix(
        mobilenet_metrics['confusion_matrix'], class_names,
        'MobileNetV2', cm_dir / 'mobilenet_confusion_matrix.png'
    )

    # ---- Model Comparison ----
    print("\nGenerating model comparison...")
    comparison_dir = config.RESULTS_DIR / 'comparison'
    comparison_dir.mkdir(parents=True, exist_ok=True)

    compare_models(cnn_metrics, mobilenet_metrics, comparison_dir)

    # Load training times if available
    training_times = None
    times_path = metrics_dir / 'training_time.json'
    if times_path.exists():
        with open(times_path, 'r') as f:
            training_times = json.load(f)

    comp_table = generate_comparison_table(cnn_metrics, mobilenet_metrics, training_times)
    with open(comparison_dir / 'model_comparison_table.json', 'w') as f:
        json.dump(comp_table, f, indent=2)

    # Export model_comparison.csv
    import pandas as pd
    df_comp = pd.DataFrame({
        'Metric': comp_table['metrics'],
        'Custom CNN': comp_table['custom_cnn'],
        'MobileNetV2': comp_table['mobilenetv2']
    })
    df_comp.to_csv(comparison_dir / 'model_comparison.csv', index=False)
    print("  Saved model_comparison.csv")

    # Print comparison
    print("\n" + "=" * 60)
    print("MODEL COMPARISON RESULTS")
    print("=" * 60)
    print(f"\n{'Metric':<25} {'Custom CNN':>12} {'MobileNetV2':>12}")
    print("-" * 50)
    print(f"{'Accuracy':<25} {cnn_metrics['accuracy']:>12.4f} {mobilenet_metrics['accuracy']:>12.4f}")
    print(f"{'Precision (Macro)':<25} {cnn_metrics['precision_macro']:>12.4f} {mobilenet_metrics['precision_macro']:>12.4f}")
    print(f"{'Recall (Macro)':<25} {cnn_metrics['recall_macro']:>12.4f} {mobilenet_metrics['recall_macro']:>12.4f}")
    print(f"{'F1-Score (Macro)':<25} {cnn_metrics['f1_macro']:>12.4f} {mobilenet_metrics['f1_macro']:>12.4f}")
    print(f"{'Total Parameters':<25} {cnn_metrics['total_params']:>12,} {mobilenet_metrics['total_params']:>12,}")
    if training_times:
        cnn_t = training_times.get('custom_cnn', 'N/A')
        mob_t = training_times.get('mobilenetv2', 'N/A')
        print(f"{'Training Time (s)':<25} {str(cnn_t):>12} {str(mob_t):>12}")

    print("\n--- Analysis ---")
    for line in comp_table['analysis']:
        print(f"  {line}")

    print(f"\nAll results saved to: {config.RESULTS_DIR}")
    print("Evaluation complete!")


if __name__ == '__main__':
    main()
