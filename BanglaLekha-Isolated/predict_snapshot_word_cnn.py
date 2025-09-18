import cv2
import numpy as np
import json
from tensorflow.keras.models import load_model

# === CONFIG ===
MODEL_PATH = "best_word_model.h5"
LABELS_PATH = "word_class_indices_cnn.json"
IMG_SIZE = 64  # Change this if your model expects another input size

# === Load model and class labels ===
model = load_model(MODEL_PATH)

with open(LABELS_PATH, "r", encoding="utf-8") as f:
    class_indices = json.load(f)

index_to_label = {v: k for k, v in class_indices.items()}


def preprocess_word_style(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    if gray.shape[0] > 700 or gray.shape[1] > 700:
        gray = cv2.resize(gray, (400, 400))

    thresh = cv2.adaptiveThreshold(gray, 255,
                                   cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY_INV,
                                   11, 3)

    kernel = np.ones((2, 2), np.uint8)
    clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    bold = cv2.dilate(clean, np.ones((3, 3), np.uint8), iterations=1)

    contours, _ = cv2.findContours(bold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        pad = 20
        x, y = max(x - pad, 0), max(y - pad, 0)
        w, h = min(w + 2 * pad, bold.shape[1] - x), min(h + 2 * pad, bold.shape[0] - y)
        cropped = bold[y:y + h, x:x + w]
    else:
        cropped = bold

    h, w = cropped.shape
    max_dim = max(h, w)
    square = np.zeros((max_dim, max_dim), dtype=np.uint8)
    y_offset = (max_dim - h) // 2
    x_offset = (max_dim - w) // 2
    square[y_offset:y_offset + h, x_offset:x_offset + w] = cropped

    resized = cv2.resize(square, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    smoothed = cv2.medianBlur(resized, 3)

    normalized = smoothed.astype('float32') / 255.0
    img_3ch = np.stack((normalized,) * 3, axis=-1)
    img_ready = np.expand_dims(img_3ch, axis=0)

    return img_ready, smoothed


def main():
    cap = cv2.VideoCapture(0)
    print("🎥 Webcam started. Press SPACE to capture and predict. Press ESC to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Could not read from webcam.")
            break

        # ✅ Mirror the frame so user sees mirrored image
        frame = cv2.flip(frame, 1)

        cv2.imshow("📸 Live Preview (Mirrored)", frame)
        key = cv2.waitKey(1)

        if key == 27:  # ESC to exit
            break
        elif key == 32:  # SPACE to capture and predict
            try:
                processed_input, display_img = preprocess_word_style(frame)
                prediction = model.predict(processed_input)
                pred_class = np.argmax(prediction)
                pred_label = index_to_label.get(pred_class, "❓ Unknown")

                print(f"🔍 Predicted Word: {pred_label} (Class #{pred_class + 1})")

                preview = cv2.cvtColor(display_img, cv2.COLOR_GRAY2BGR)
                label_display = f"{pred_label}"
                cv2.putText(preview, label_display, (5, 60), cv2.FONT_HERSHEY_SIMPLEX,
                            2, (0, 255, 0), 3, cv2.LINE_AA)
                cv2.imshow("🧹 Processed & Predicted", preview)
                cv2.waitKey(1500)

            except Exception as e:
                print("⚠️ Error during prediction:", e)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
