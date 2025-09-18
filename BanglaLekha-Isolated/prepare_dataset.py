import os
import shutil
from sklearn.model_selection import train_test_split

# ✅ Final full mapping: folder 1 → 84 → Bangla characters
bangla_characters = [
    'অ', 'আ', 'ই', 'ঈ', 'উ', 'ঊ', 'ঋ', 'এ', 'ঐ', 'ও', 'ঔ',      # 1–11
    'ক', 'খ', 'গ', 'ঘ', 'ঙ', 'চ', 'ছ', 'জ', 'ঝ', 'ঞ',           # 12–21
    'ট', 'ঠ', 'ড', 'ঢ', 'ণ', 'ত', 'থ', 'দ', 'ধ', 'ন',           # 22–31
    'প', 'ফ', 'ব', 'ভ', 'ম', 'য', 'র', 'ল', 'শ', 'ষ', 'স', 'হ', # 32–43
    'ড়', 'ঢ়', 'য়', 'ৎ', 'ং',                                    # 44–48
    'ঃ', 'ঁ',                                                   # 49–50 (Bishorgo, Chondrobindu)
    '০', '১', '২', '৩', '৪', '৫', '৬', '৭', '৮', '৯',           # 51–60
    'ক্ষ', 'ব্দ', 'ঙ্গে', 'স্ক', 'স্ফ', 'স্থ', 'চ্ছ', 'ক্ত', 'স্ন', 'ষ্ণ',  # 61–70
    'ম্প', 'হ্ম', 'প্ত', 'ম্ব', 'ন্ত', 'দ্ভ', 'ত্থ', 'ষ্ঠ', 'ল্প', 'ষ্প',  # 71–80
    'ন্দ', 'ন্ধ', 'ম্ম', 'ণ্ঠ'                                  # 81–84
]

# Paths
BASE_DIR = os.getcwd()
SOURCE_DIR = os.path.join(BASE_DIR, "images")
OUTPUT_DIR = os.path.join(BASE_DIR, "BanglaLekha-Isolated")
TRAIN_DIR = os.path.join(OUTPUT_DIR, "Train")
TEST_DIR = os.path.join(OUTPUT_DIR, "Test")

# Collect images
all_images = []
for i in range(1, 85):  # 1 to 84
    folder_path = os.path.join(SOURCE_DIR, str(i))
    if not os.path.isdir(folder_path):
        continue

    label = bangla_characters[i - 1]  # 0-indexed
    for file in os.listdir(folder_path):
        if file.lower().endswith(".png"):
            full_path = os.path.join(folder_path, file)
            all_images.append((full_path, label))

# Split
train_data, test_data = train_test_split(
    all_images, test_size=0.2, random_state=42,
    stratify=[lbl for _, lbl in all_images]
)

# Copy
def copy_data(data, target_dir):
    for src_path, label in data:
        dst_folder = os.path.join(target_dir, label)
        os.makedirs(dst_folder, exist_ok=True)
        dst_path = os.path.join(dst_folder, os.path.basename(src_path))
        shutil.copy(src_path, dst_path)

copy_data(train_data, TRAIN_DIR)
copy_data(test_data, TEST_DIR)

print("✅ Dataset with all 84 Bangla characters organized into Train/ and Test/ folders.")
