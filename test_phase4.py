import numpy as np
from PIL import Image
from pathlib import Path
from src import config
from src.utils import load_trained_model
from src.predict import load_and_preprocess_image, predict_single
from src.gradcam import generate_gradcam_visualization

def test_phase4():
    print("=== Phase 4 Pipeline Verification ===")
    
    # 1. Locate test image
    test_img_dir = Path('data/processed/test/Tomato___Bacterial_spot')
    test_imgs = [p for p in test_img_dir.iterdir() if p.suffix.lower() in ['.jpg', '.jpeg', '.png']]
    assert len(test_imgs) > 0, "No test images found in data/processed/test/Tomato___Bacterial_spot"
    test_img_path = test_imgs[0]
    print(f"[x] Test image located: {test_img_path}")
    
    # 2. Test Custom CNN prediction
    cnn_path = config.MODELS_DIR / 'custom_cnn.keras'
    assert cnn_path.exists(), "custom_cnn.keras missing"
    cnn_model = load_trained_model(str(cnn_path))
    img_array = np.array(Image.open(test_img_path).convert('RGB'))
    preprocessed = load_and_preprocess_image(img_array)
    res_cnn = predict_single(cnn_model, preprocessed)
    print(f"[x] Custom CNN Prediction: {res_cnn['class']} | Confidence: {res_cnn['confidence']:.4f}")
    
    # 3. Test MobileNetV2 prediction
    mob_path = config.MODELS_DIR / 'mobilenetv2.keras'
    assert mob_path.exists(), "mobilenetv2.keras missing"
    mob_model = load_trained_model(str(mob_path))
    res_mob = predict_single(mob_model, preprocessed)
    print(f"[x] MobileNetV2 Prediction: {res_mob['class']} | Confidence: {res_mob['confidence']:.4f}")
    
    # 4. Test Grad-CAM visualization for both models
    orig_cnn, hm_cnn, overlay_cnn, pred_cls_cnn = generate_gradcam_visualization(cnn_model, img_array)
    assert overlay_cnn is not None, "Custom CNN Grad-CAM overlay generation failed"
    print(f"[x] Custom CNN Grad-CAM generated successfully for class: {pred_cls_cnn}")

    orig_mob, hm_mob, overlay_mob, pred_cls_mob = generate_gradcam_visualization(mob_model, img_array)
    assert overlay_mob is not None, "MobileNetV2 Grad-CAM overlay generation failed"
    print(f"[x] MobileNetV2 Grad-CAM generated successfully for class: {pred_cls_mob}")
    
    # 5. Test results file existence
    req_files = [
        config.RESULTS_DIR / 'metrics' / 'dataset_summary.json',
        config.RESULTS_DIR / 'metrics' / 'cnn_metrics.json',
        config.RESULTS_DIR / 'metrics' / 'mobilenet_metrics.json',
        config.RESULTS_DIR / 'comparison' / 'model_comparison_table.json',
        config.RESULTS_DIR / 'comparison' / 'model_comparison.png',
        config.RESULTS_DIR / 'confusion_matrices' / 'cnn_confusion_matrix.png',
        config.RESULTS_DIR / 'confusion_matrices' / 'mobilenet_confusion_matrix.png',
        config.RESULTS_DIR / 'plots' / 'cnn_accuracy.png',
        config.RESULTS_DIR / 'plots' / 'mobilenet_accuracy.png',
    ]
    for f in req_files:
        assert f.exists(), f"Missing required result file: {f}"
    print(f"[x] All {len(req_files)} result files verified on disk.")

if __name__ == '__main__':
    test_phase4()
