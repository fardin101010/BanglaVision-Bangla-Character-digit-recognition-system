import json
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

# === CONFIG ===
MODEL_PATH = "best_word_model.h5"
LABELS_PATH = "word_class_indices_cnn.json"
IMG_SIZE = 64
TEST_IMAGE_PATH = "university.jpg"

# === Load model and labels ===
model = load_model(MODEL_PATH)

with open(LABELS_PATH, "r", encoding="utf-8") as f:
    class_indices = json.load(f)

index_to_label = {v: k for k, v in class_indices.items()}

# === Load and preprocess image ===
img = cv2.imread(TEST_IMAGE_PATH)
if img is None:
    print("❌ Error: Image not found or cannot be read.")
    exit(1)

# Step 1: Convert to grayscale
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Step 2: Normalize lighting with morphological closing
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
normalized = cv2.divide(gray, bg, scale=255)

# Step 3: Threshold the image to get clean black text
_, thresh = cv2.threshold(normalized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# Step 4: Invert so text is black on white
inverted = 255 - thresh

# Step 5: Find contours to crop word
contours, _ = cv2.findContours(inverted, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

if not contours:
    print("❌ No handwriting found!")
    exit(1)

# Get bounding box around all contours
x, y, w, h = cv2.boundingRect(np.vstack(contours))
pad = 20
x, y = max(x - pad, 0), max(y - pad, 0)
w, h = w + 2 * pad, h + 2 * pad
cropped = inverted[y:y+h, x:x+w]

# Step 6: Resize and pad to 64x64 while maintaining aspect ratio
def resize_and_pad(image, size):
    h, w = image.shape
    scale = size / max(h, w)
    resized = cv2.resize(image, (int(w*scale), int(h*scale)))
    pad_h = (size - resized.shape[0]) // 2
    pad_w = (size - resized.shape[1]) // 2
    padded = cv2.copyMakeBorder(resized,
                                 pad_h, size - resized.shape[0] - pad_h,
                                 pad_w, size - resized.shape[1] - pad_w,
                                 borderType=cv2.BORDER_CONSTANT, value=255)
    return padded

processed = resize_and_pad(cropped, IMG_SIZE)

# Step 7: Convert grayscale to RGB (needed for model input shape: 64x64x3)
processed_rgb = cv2.cvtColor(processed, cv2.COLOR_GRAY2RGB)

# Step 8: Normalize and expand dims
img_array = img_to_array(processed_rgb) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Optional: Preview the final cleaned image
cv2.imshow("🧼 Cleaned Input", processed_rgb)
cv2.waitKey(0)
cv2.destroyAllWindows()

# === Predict ===
prediction = model.predict(img_array)
pred_index = np.argmax(prediction)
confidence = np.max(prediction)
predicted_label = index_to_label.get(pred_index, "❓ Unknown")

# === Output ===
print(f"\n🔍 Predicted Word: {predicted_label.upper()} ({predicted_label})")
print(f"📊 Confidence: {confidence * 100:.2f}%")
print(f"📈 Raw Prediction Vector: {prediction}")