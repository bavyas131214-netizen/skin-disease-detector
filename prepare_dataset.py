import os
import pandas as pd
import shutil
from sklearn.model_selection import train_test_split

metadata_path = "dataset/archive (1)/HAM10000_metadata.csv"
image_dir1 = "dataset/archive (1)/HAM10000_images_part_1"
image_dir2 = "dataset/archive (1)/HAM10000_images_part_2"

dataset_path = "dataset"

folders = [
    "dataset/train/normal",
    "dataset/train/suspicious",
    "dataset/test/normal",
    "dataset/test/suspicious"
]

for folder in folders:
    os.makedirs(folder, exist_ok=True)

df = pd.read_csv(metadata_path)

normal_classes = ["nv", "bkl", "df", "vasc"]
suspicious_classes = ["mel", "bcc", "akiec"]

def get_label(dx):
    if dx in normal_classes:
        return "normal"
    elif dx in suspicious_classes:
        return "suspicious"
    else:
        return None

df["label"] = df["dx"].apply(get_label)
df = df.dropna()

train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

def move_images(dataframe, split):
    for _, row in dataframe.iterrows():
        image_name = row["image_id"] + ".jpg"
        label = row["label"]

        src1 = os.path.join(image_dir1, image_name)
        src2 = os.path.join(image_dir2, image_name)

        src = src1 if os.path.exists(src1) else src2

        dst = os.path.join(dataset_path, split, label, image_name)

        shutil.copy(src, dst)

move_images(train_df, "train")
move_images(test_df, "test")

print("Dataset prepared successfully!")