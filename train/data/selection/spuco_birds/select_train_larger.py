import os
import pandas as pd
import glob

from PIL import Image
from torch.utils.data import Dataset
from natsort import natsorted
import random

basepath="./datasets/spuco/spuco_birds/train"
n_train_images = 750 - 75
n_train_images_bias_conflicting = 75

labels = []
backgrounds = []
image_paths = []

landbirds_land_path = os.path.join(basepath, "landbirds","land")
print("Landbirds land path:", landbirds_land_path)
waterbirds_water_path = os.path.join(basepath, "waterbirds","water")

landbirds_land_files = glob.glob(os.path.join(landbirds_land_path, "*.jpg"))
waterbirds_water_files = glob.glob(os.path.join(waterbirds_water_path, "*.jpg"))

# sort the filenames to ensure consistent ordering
landbirds_land_files = natsorted(landbirds_land_files)
waterbirds_water_files = natsorted(waterbirds_water_files)
print("Number of landbird land images:", len(landbirds_land_files))
print("Number of waterbird water images:", len(waterbirds_water_files))

# deterministic shuffle
random.seed(42)
random.shuffle(landbirds_land_files)
random.shuffle(waterbirds_water_files)

print("Using "+str(n_train_images)+" images from each group for training. Shuffle with deterministic seed 42 before selecting the images.")

for i in range(n_train_images):
    image_paths.append(landbirds_land_files[i])
    labels.append(0)
    backgrounds.append(0)

for i in range(n_train_images):
    image_paths.append(waterbirds_water_files[i])
    labels.append(1)
    backgrounds.append(1)

# This script writes image paths, labels, and backgrounds to a file, comma-separated
output_file = "./train/data/selection/spuco_birds/ablations/larger_trainset/train_split.txt"


with open(output_file, "w") as f:
    for path, label, background in zip(image_paths, labels, backgrounds):
        f.write(f"{path},{label},{background}\n")


landbirds_water_path = os.path.join(basepath, "landbirds","water")
waterbirds_land_path = os.path.join(basepath, "waterbirds","land")

landbirds_water_files = glob.glob(os.path.join(landbirds_water_path, "*.jpg"))
waterbirds_land_files = glob.glob(os.path.join(waterbirds_land_path, "*.jpg"))

# sort the filenames to ensure consistent ordering
landbirds_water_files = natsorted(landbirds_water_files)
waterbirds_land_files = natsorted(waterbirds_land_files)
print("Number of landbird water images:", len(landbirds_water_files))
print("Number of waterbird land images:", len(waterbirds_land_files))

print("Using "+str(n_train_images_bias_conflicting)+" bias-conflicting images from each group for training. Shuffle with deterministic seed 42 before selecting the images.")

for i in range(n_train_images_bias_conflicting):
    image_paths.append(landbirds_water_files[i])
    labels.append(0)
    backgrounds.append(1)
    
for i in range(n_train_images_bias_conflicting):
    image_paths.append(waterbirds_land_files[i])
    labels.append(1)
    backgrounds.append(0)

with open(output_file, "a") as f:  # append to the same file
    for path, label, background in zip(image_paths[-2*n_train_images_bias_conflicting:], labels[-2*n_train_images_bias_conflicting:], backgrounds[-2*n_train_images_bias_conflicting:]):
        f.write(f"{path},{label},{background}\n")