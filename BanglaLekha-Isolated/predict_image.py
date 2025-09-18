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

IMG_SIZE = 64  # Model input size
IMAGE_PATH = "ungo.jpg"  # 🖼️ Replace with your image file path
MODEL_PATH = "best_model.h5"   # ✅ Make sure your trained model is here

# ✅ Preprocessing function that mimics SignWell signature style
def preprocess_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"❌ Cannot read image from: {img_path}")

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Resize large images for faster processing
    if gray.shape[0] > 700 or gray.shape[1] > 700:
        gray = cv2.resize(gray, (400, 400))

    # Adaptive threshold: creates white strokes on black background
    thresh = cv2.adaptiveThreshold(gray, 255,
                                   cv2.ADAPTIVE_THRESH_MEAN_C,
                                   cv2.THRESH_BINARY_INV,
                                   11, 3)

    # Morphological opening: remove noise
    kernel = np.ones((2, 2), np.uint8)
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    # Dilation: thicken strokes to look like digital ink
    thick = cv2.dilate(cleaned, np.ones((3, 3), np.uint8), iterations=1)

    # Find largest contour and crop
    contours, _ = cv2.findContours(thick, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        c = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(c)
        pad = 20
        x, y = max(x - pad, 0), max(y - pad, 0)
        w = min(w + 2 * pad, thick.shape[1] - x)
        h = min(h + 2 * pad, thick.shape[0] - y)
        cropped = thick[y:y + h, x:x + w]
    else:
        cropped = thick  # fallback if no contour

    # Make a square black canvas and center the cropped image
    h, w = cropped.shape
    max_dim = max(h, w)
    square = np.zeros((max_dim, max_dim), dtype=np.uint8)
    y_offset = (max_dim - h) // 2
    x_offset = (max_dim - w) // 2
    square[y_offset:y_offset + h, x_offset:x_offset + w] = cropped

    # Resize to model input size
    resized = cv2.resize(square, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

    # Optional median blur for cleanup
    blurred = cv2.medianBlur(resized, 3)

    # Normalize and reshape for model input
    normalized = blurred.astype('float32') / 255.0
    img_3ch = np.stack((normalized,) * 3, axis=-1)  # Make it 3-channel (RGB)
    img_ready = np.expand_dims(img_3ch, axis=0)     # Add batch dimension

    return img_ready

# ✅ Predict function
def predict_image(img_path):
    # Load your trained model
    model = load_model(MODEL_PATH)

    # Preprocess the image using digital-style conversion
    img = preprocess_image(img_path)

    # Predict using the model
    prediction = model.predict(img)
    pred_class = np.argmax(prediction)
    predicted_label = class_names[pred_class]

    # Show result
    print(f"🔍 Predicted Character: {predicted_label} (Class #{pred_class + 1:03d})")

# ✅ Main trigger
if __name__ == "__main__":
    predict_image(IMAGE_PATH)
