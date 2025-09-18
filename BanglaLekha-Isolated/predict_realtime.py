import cv2
import numpy as np
from tensorflow.keras.models import load_model

# ✅ Class mapping (1–84): Bangla digits and characters
class_names = [
    'অ', 'আ', 'ই', 'ঈ', 'উ', 'ঊ', 'ঋ', 'এ', 'ঐ', 'ও', 'ঔ',
    'ক', 'খ', 'গ', 'ঘ', 'ঙ', 'চ', 'ছ', 'জ', 'ঝ', 'ঞ',
    'ট', 'ঠ', 'ড', 'ঢ', 'ণ', 'ত', 'থ', 'দ', 'ধ', 'ন',
    'প', 'ফ', 'ব', 'ভ', 'ম', 'য', 'র', 'ল', 'শ', 'ষ',
    'স', 'হ', 'ড়', 'ঢ়', 'য়', 'ৎ', 'ং', 'ঃ', 'ঁ',
    '০', '১', '২', '৩', '৪', '৫', '৬', '৭', '৮', '৯',
    'ক্ষ', 'ব্দ', 'ঙ্গ', 'স্ক', 'স্ফ', 'স্থ', 'চ্ছ', 'ক্ত',
    'স্ন', 'ষ্ণ', 'ম্প', 'হ্ম', 'প্ত', 'ম্ব', 'ন্ত', 'দ্ভ',
    'ত্ব', 'ষ্ঠ', 'ল্প', 'ষ্প', 'ন্দ', 'ন্ধ', 'ম্ম', 'ণ্ঠ'
]

IMG_SIZE = 64
model = load_model("best_model.h5")

def signature_style_preprocessing(frame):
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
    print("📷 Press SPACE to predict. Press ESC to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Could not grab frame.")
            break

        cv2.imshow("📷 Webcam View - Hold Character", frame)
        key = cv2.waitKey(1)

        if key == 27:  # ESC
            break
        elif key == 32:  # SPACE
            try:
                processed_input, display_img = signature_style_preprocessing(frame)
                pred = model.predict(processed_input)
                pred_class = np.argmax(pred)
                predicted_label = class_names[pred_class]

                # ✅ Terminal shows Bangla character
                print(f"🔍 Predicted Character: {predicted_label} (Class #{pred_class+1:03d})")

                # ✅ OpenCV overlay uses class number (since Bangla won't render)
                preview = cv2.cvtColor(display_img, cv2.COLOR_GRAY2BGR)
                label_display = f"Class #{pred_class+1:03d}"  # Display index
                cv2.putText(preview, label_display, (5, 60), cv2.FONT_HERSHEY_SIMPLEX,
                            2, (0, 255, 0), 3, cv2.LINE_AA)
                cv2.imshow("🧹 Processed (Digital-Like)", preview)
                cv2.waitKey(1500)

            except Exception as e:
                print("⚠️ Error in processing:", e)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
