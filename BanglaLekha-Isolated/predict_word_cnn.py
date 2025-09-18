# predict_word_cnn.py
import os
import json
import argparse
import numpy as np
import cv2
from tensorflow.keras.models import load_model

# === CONFIG ===
MODEL_PATH = "best_word_model.h5"
LABELS_PATH = "word_class_indices.json"

# Default test image (edit or pass via CLI)
DEFAULT_TEST_IMAGE = "gazipur.jpg"

# Debug outputs
OUT_DIR = "predict_debug"
os.makedirs(OUT_DIR, exist_ok=True)

# -------------------------
def load_model_and_labels(model_path=MODEL_PATH, labels_path=LABELS_PATH):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"Labels JSON not found: {labels_path}")
    model = load_model(model_path)
    with open(labels_path, "r", encoding="utf-8") as f:
        class_indices = json.load(f)
    idx_to_label = {v: k for k, v in class_indices.items()}
    return model, class_indices, idx_to_label

# -------------------------
def simple_preprocess(img_bgr, target_size):
    """
    Simple preprocessing that matches training generator:
      - Resize to target_size (W,H)
      - Convert BGR->RGB (Keras uses RGB convention for pre-trained models)
      - Convert to float32 and rescale by 1/255.0
    No binarization or thresholding here.
    """
    if img_bgr is None:
        raise ValueError("Input image is None")
    # Resize
    resized = cv2.resize(img_bgr, (target_size[1], target_size[0]), interpolation=cv2.INTER_AREA)
    # Convert BGR->RGB
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    # Scale
    x = rgb.astype("float32") / 255.0
    return x

# -------------------------
def predict_image(model, idx_to_label, image_path, show_debug=True):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    # Get model input size
    in_shape = model.input_shape  # (None, H, W, C)
    if in_shape is None or len(in_shape) != 4:
        target_h, target_w = 224, 224
    else:
        _, target_h, target_w, _ = in_shape
        if target_h is None or target_w is None:
            target_h, target_w = 224, 224

    model_input = simple_preprocess(img, (target_h, target_w))
    # Save debug resized image
    cv2.imwrite(os.path.join(OUT_DIR, "debug_resized_input.png"), cv2.cvtColor((model_input*255).astype("uint8"), cv2.COLOR_RGB2BGR))

    x = np.expand_dims(model_input, axis=0)
    preds = model.predict(x)
    preds = preds.flatten()
    top_idx = preds.argsort()[::-1][:3]  # top-3

    print("\nTop-3 Predictions:")
    for rank, i in enumerate(top_idx, start=1):
        label = idx_to_label.get(int(i), "unknown")
        print(f" {rank}. {label} -> {preds[i]*100:.2f}%")

    best_i = int(np.argmax(preds))
    best_label = idx_to_label.get(best_i, "unknown")
    best_conf = float(np.max(preds))

    print(f"\n🔍 Predicted: {best_label} (index {best_i})")
    print(f"📊 Confidence: {best_conf*100:.2f}%")
    print("📈 Raw vector:", preds.tolist())

    # show a small combined window: original + resized input
    if show_debug:
        try:
            small_orig = cv2.resize(img, (300, 300))
            small_resized = cv2.resize(cv2.cvtColor((model_input*255).astype("uint8"), cv2.COLOR_RGB2BGR), (300, 300))
            combined = np.hstack([small_orig, small_resized])
            cv2.imshow("original | model_input", combined)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        except Exception:
            pass

    return best_label, best_conf, preds

# -------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict Bangla word from an image (uses model trained with rescale=1./255).")
    parser.add_argument("--image", "-i", type=str, default=None, help="Path to image to predict (overrides default).")
    parser.add_argument("--no-debug", action="store_true", help="Disable debug image display/saving.")
    args = parser.parse_args()

    image_path = args.image if args.image else DEFAULT_TEST_IMAGE
    model, class_indices, idx_to_label = load_model_and_labels(MODEL_PATH, LABELS_PATH)
    predict_image(model, idx_to_label, image_path, show_debug=not args.no_debug)
