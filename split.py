import os, shutil, random
import cv2

# ======================
# CONFIG
# ======================
BASE_DIR = r""

SRC_IMG = os.path.join(BASE_DIR, "images")
SRC_LBL = os.path.join(BASE_DIR, "labels")

class_names = [
    '2 Taka', '5 Taka', '10 Taka', '20 Taka',
    '50 Taka', '100 Taka', '200 Taka', '500 Taka', '1000 Taka'
]

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15
MIN_TRAIN_IMAGES = 20  # কম হলে augmentation করবে

# ======================
# CREATE FOLDERS
# ======================
for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(BASE_DIR, split, "images"), exist_ok=True)
    os.makedirs(os.path.join(BASE_DIR, split, "labels"), exist_ok=True)

# ======================
# CLASS-WISE GROUPING
# ======================
class_images = {}

for img in os.listdir(SRC_IMG):
    if img.endswith((".jpg", ".png")):
        cls = img.split("_")[0]   # ধরছি filename ঠিক আছে
        class_images.setdefault(cls, []).append(img)

# ======================
# SAFE AUGMENTATION (BRIGHTNESS ONLY)
# ======================
def augment_image(img_path, save_dir, base_name):
    img = cv2.imread(img_path)
    if img is None:
        return

    bright = cv2.convertScaleAbs(img, alpha=1.2, beta=30)
    cv2.imwrite(
        os.path.join(save_dir, base_name + "_bright.jpg"),
        bright
    )

# ======================
# SPLIT & COPY
# ======================
for cls, imgs in class_images.items():
    random.shuffle(imgs)
    n = len(imgs)

    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)

    split_map = {
        "train": imgs[:n_train],
        "val": imgs[n_train:n_train + n_val],
        "test": imgs[n_train + n_val:]
    }

    # Copy original files
    for split, files in split_map.items():
        for f in files:
            shutil.copy(
                os.path.join(SRC_IMG, f),
                os.path.join(BASE_DIR, split, "images", f)
            )

            lbl = f.replace(".jpg", ".txt").replace(".png", ".txt")
            shutil.copy(
                os.path.join(SRC_LBL, lbl),
                os.path.join(BASE_DIR, split, "labels", lbl)
            )

    # ======================
    # AUGMENT RARE CLASSES
    # ======================
    if len(split_map["train"]) < MIN_TRAIN_IMAGES:
        for f in split_map["train"]:
            base_name = os.path.splitext(f)[0]

            # augment image
            augment_image(
                os.path.join(SRC_IMG, f),
                os.path.join(BASE_DIR, "train", "images"),
                base_name
            )

            # duplicate label (SAFE)
            shutil.copy(
                os.path.join(SRC_LBL, base_name + ".txt"),
                os.path.join(BASE_DIR, "train", "labels", base_name + "_bright.txt")
            )

print("✅ Dataset split + safe augmentation done")

# ======================
# AUTO CREATE data.yaml
# ======================
data_yaml_path = os.path.join(BASE_DIR, "data.yaml")

with open(data_yaml_path, "w") as f:
    f.write(f"""train: {BASE_DIR}/train/images
val: {BASE_DIR}/val/images
test: {BASE_DIR}/test/images

nc: {len(class_names)}
names:
""")
    for name in class_names:
        f.write(f"  - {name}\n")

print("✅ data.yaml created at:", data_yaml_path)
