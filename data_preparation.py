import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split
import cv2
import numpy as np
import glob
import random


class MedicalImageDataPrep:
    def __init__(self, data_dir="data/raw", output_dir="data/processed"):
        self.data_dir = data_dir
        self.output_dir = output_dir

    def create_directory_structure(self):
        """Tạo cấu trúc thư mục lưu dữ liệu"""
        dirs = [
            'data/raw',
            'data/processed/train',
            'data/processed/val',
            'data/processed/test',
            'models',
            'results/xai_outputs',
            'logs'
        ]
        for d in dirs:
            os.makedirs(d, exist_ok=True)
        print("✅ Directory structure created.")

    def preprocess_images(self, img_path, target_size=(224, 224)):
        """Tiền xử lý ảnh y tế"""
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None

        # Tăng tương phản bằng CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img = clahe.apply(img)

        # Resize và chuẩn hoá
        img = cv2.resize(img, target_size)
        img = img / 255.0
        return img

    def data_quality_check(self):
        """Kiểm tra ảnh lỗi"""
        corrupted = []
        for root, dirs, files in os.walk(self.data_dir):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    try:
                        img = cv2.imread(os.path.join(root, file))
                        if img is None:
                            corrupted.append(file)
                    except:
                        corrupted.append(file)
        if corrupted:
            print(f"⚠️ Found {len(corrupted)} corrupted images.")
        else:
            print("✅ No corrupted images found.")
        return corrupted

    def split_dataset(self, test_size=0.15, val_size=0.15):
        """Chia dữ liệu train/val/test"""
        raw_dir = self.data_dir

        # Nếu dataset nằm trong thư mục con (COVID-19_Radiography_Dataset)
        subfolders = os.listdir(raw_dir)
        if len(subfolders) == 1 and "COVID-19_Radiography_Dataset" in subfolders[0]:
            raw_dir = os.path.join(raw_dir, subfolders[0])

        print(f"📂 Found labels: {os.listdir(raw_dir)}")

        # Các lớp (COVID, Normal, Lung_Opacity, Viral Pneumonia)
        for label in os.listdir(raw_dir):
            label_path = os.path.join(raw_dir, label)

            # Skip file zip
            if not os.path.isdir(label_path):
                continue

            # Kiểm tra xem có thư mục images bên trong không
            image_folder = os.path.join(label_path, "images")
            if not os.path.exists(image_folder):
                print(f"⚠️ No 'images/' folder found for label: {label}")
                continue

            img_files = glob.glob(os.path.join(image_folder, "*.png"))
            if len(img_files) == 0:
                print(f"⚠️ No images found for label: {label}")
                continue

            # Chia dữ liệu
            train_files, temp_files = train_test_split(img_files, test_size=test_size + val_size, random_state=42)
            val_files, test_files = train_test_split(temp_files, test_size=test_size / (test_size + val_size), random_state=42)

            for split_name, split_files in zip(["train", "val", "test"], [train_files, val_files, test_files]):
                split_dir = os.path.join(self.output_dir, split_name, label)
                os.makedirs(split_dir, exist_ok=True)

                for f in split_files:
                    shutil.copy(f, os.path.join(split_dir, os.path.basename(f)))

        print("✅ Data successfully split into train/val/test.")


def generate_metadata_csv(processed_dir="data/processed", output_csv="data/metadata.csv"):
    """Sinh metadata CSV (thông tin ảnh + label + split)"""
    records = []
    for split in ["train", "val", "test"]:
        split_path = os.path.join(processed_dir, split)
        if not os.path.exists(split_path):
            continue
        for label in os.listdir(split_path):
            img_paths = glob.glob(os.path.join(split_path, label, "*.png"))
            for path in img_paths:
                records.append({
                    "image_id": os.path.basename(path),
                    "file_path": path,
                    "label": label,
                    "split": split,
                    "age": random.randint(30, 80),
                    "gender": random.choice(["Male", "Female"])
                })
    df = pd.DataFrame(records)
    df.to_csv(output_csv, index=False)
    print(f"✅ Metadata saved to {output_csv} ({len(df)} records).")


# ======================
# 🚀 CHẠY TOÀN BỘ QUY TRÌNH
# ======================
if __name__ == "__main__":
    prep = MedicalImageDataPrep('data/raw', 'data/processed')
    prep.create_directory_structure()
    corrupted = prep.data_quality_check()
    prep.split_dataset()
    generate_metadata_csv()
