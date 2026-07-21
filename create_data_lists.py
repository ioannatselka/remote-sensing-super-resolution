"""
Creates train/val/test JSON splits for the NWPU-RESISC45 dataset.

Splits each class into test/val images and puts the rest into train. 

Usage:
    1. Set DATASET_ROOT below to point to your local copy of NWPU-RESISC45.
    2. Run this script from the project root:
        python create_data_lists.py
    This creates train_images.json, val_images.json, and test_images.json
    in the project root.
"""

import os
import json
import random

# update this to point to your local dataset directory
DATASET_ROOT = r"C:\Users\igt\Downloads\SuperRes4EO\NWPU-RESISC45\NWPU-RESISC45"

TEST_PER_CLASS = 20
VAL_PER_CLASS = 20

random.seed(42)

class_folders = []

for name in os.listdir(DATASET_ROOT):
    full_path = os.path.join(DATASET_ROOT, name)
    if os.path.isdir(full_path):
        class_folders.append(name)

train_paths = []
val_paths = []
test_paths = []

for class_name in class_folders:
    class_dir = os.path.join(DATASET_ROOT, class_name)

    image_files = [f for f in os.listdir(class_dir) if f.endswith(".jpg")]
    random.shuffle(image_files)

    test_files = image_files[:TEST_PER_CLASS]
    val_files = image_files[TEST_PER_CLASS:TEST_PER_CLASS + VAL_PER_CLASS]
    train_files = image_files[TEST_PER_CLASS + VAL_PER_CLASS:]

    print(class_name, len(train_files), len(test_files), len(val_files))

    train_paths.extend(os.path.join(class_dir, f) for f in train_files)
    val_paths.extend(os.path.join(class_dir, f) for f in val_files)
    test_paths.extend(os.path.join(class_dir, f) for f in test_files)

print(f"Total train images: {len(train_paths)}")
print(f"Total val images: {len(val_paths)}")
print(f"Total test images: {len(test_paths)}")

with open("train_images.json", "w") as f:
    json.dump(train_paths, f)

with open("val_images.json", "w") as f:
    json.dump(val_paths, f)

with open("test_images.json", "w") as f:
    json.dump(test_paths, f)

print("Saved train_images.json, val_images.json, test_images.json")