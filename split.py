import os
import random
import shutil

# ============================
# USER SETTINGS (D: drive)
# ============================

# Original dataset folder (images + labels)
SOURCE_DIR = r"D:\project\dataset"        

# Destination folder for split dataset
DEST_DIR   = r"D:\project\dataset_split"  

IMAGE_DIR = os.path.join(SOURCE_DIR, "images")
LABEL_DIR = os.path.join(SOURCE_DIR, "labels")

# Class names (label ID অনুযায়ী)
class_names = ['one taka', 'two taka', 'five taka', 'ten taka', 'twenty taka']

# Split ratios
TRAIN_RATIO = 0.85
VAL_RATIO = 0.05
TEST_RATIO = 0.10

# ============================
# CREATE OUTPUT FOLDERS
# ============================
os.makedirs(DEST_DIR, exist_ok=True)
for split in ["train", "val", "test"]:
    os.makedirs(os.path.join(DEST_DIR, split, "images"), exist_ok=True)
    os.makedirs(os.path.join(DEST_DIR, split, "labels"), exist_ok=True)
    print(f"✅ Folder created: {os.path.join(DEST_DIR, split, 'images')}")

# ============================
# READ & SHUFFLE IMAGES
# ============================
images = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
random.shuffle(images)

total = len(images)
train_end = int(total * TRAIN_RATIO)
val_end = train_end + int(total * VAL_RATIO)

train_images = images[:train_end]
val_images = images[train_end:val_end]
test_images = images[val_end:]

# ============================
# COPY FILES FUNCTION
# ============================
def copy_files(image_list, split):
    for img in image_list:
        img_src = os.path.join(IMAGE_DIR, img)
        label_name = os.path.splitext(img)[0] + ".txt"
        lbl_src = os.path.join(LABEL_DIR, label_name)

        img_dst = os.path.join(DEST_DIR, split, "images", img)
        lbl_dst = os.path.join(DEST_DIR, split, "labels", label_name)

        shutil.copy(img_src, img_dst)

        if os.path.exists(lbl_src):
            shutil.copy(lbl_src, lbl_dst)
        else:
            print(f"⚠ Label missing for: {img}")

# ============================
# COPY DATA
# ============================
copy_files(train_images, "train")
copy_files(val_images, "val")
copy_files(test_images, "test")

# ============================
# CREATE data.yaml
# ============================
yaml_path = os.path.join(DEST_DIR, "data.yaml")
yaml_content = f"""
path: {os.path.abspath(DEST_DIR)}

train: train/images
val: val/images
test: test/images

nc: {len(class_names)}

names:
"""
for i, name in enumerate(class_names):
    yaml_content += f"  {i}: {name}\n"

with open(yaml_path, "w") as f:
    f.write(yaml_content.strip())

# ============================
# DONE
# ============================
if os.path.exists(yaml_path):
    print(f"\n✅ data.yaml created successfully at:\n{yaml_path}")
else:
    print("\n❌ data.yaml NOT found!")

print("\n✅ Dataset split completed!")
print(f"Total images : {total}")
print(f"Train        : {len(train_images)}")
print(f"Validation   : {len(val_images)}")
print(f"Test         : {len(test_images)}")
