import os
import shutil
from sklearn.model_selection import train_test_split
import numpy as np

# Set seed for reproducibility
np.random.seed(42)

# Define paths
dataset_root = 'resized_images'
output_root = 'dataset_split'
os.makedirs(output_root, exist_ok=True)

# Step 1: Gather image paths and labels
image_paths = []
labels = []
class_names = sorted(os.listdir(dataset_root))
class_to_idx = {class_name: idx for idx, class_name in enumerate(class_names)}

for class_name in class_names:
    class_dir = os.path.join(dataset_root, class_name)
    if os.path.isdir(class_dir):
        for img_name in os.listdir(class_dir):
            img_path = os.path.join(class_dir, img_name)
            if img_path.endswith(('.jpg', '.jpeg', '.png')):
                image_paths.append(img_path)
                labels.append(class_to_idx[class_name])

# Step 2: Split 20% for test
train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
    image_paths, labels, test_size=0.2, stratify=labels, random_state=42
)

# Step 3: Split 10% (of total = 12.5% of remaining) for validation
val_ratio = 0.125  # 12.5% of the 80% = 10% of total
train_paths, val_paths, train_labels, val_labels = train_test_split(
    train_val_paths, train_val_labels, test_size=val_ratio, stratify=train_val_labels, random_state=42
)

# Step 4: Copy to directories
splits = {
    'train': (train_paths, train_labels),
    'validation': (val_paths, val_labels),
    'test': (test_paths, test_labels)
}

for split_name, (paths, labels) in splits.items():
    split_dir = os.path.join(output_root, split_name)
    os.makedirs(split_dir, exist_ok=True)

    for img_path, label in zip(paths, labels):
        class_name = class_names[label]
        class_dir = os.path.join(split_dir, class_name)
        os.makedirs(class_dir, exist_ok=True)
        shutil.copy(img_path, os.path.join(class_dir, os.path.basename(img_path)))

    print(f"Copied {len(paths)} images to '{split_name}' split.")

print("\n✅ Dataset splitting complete with 70/20/10 ratio.")
