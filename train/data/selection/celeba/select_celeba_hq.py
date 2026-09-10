import pandas as pd
import numpy as np
import os

from torchvision import transforms, datasets, models
from torch.utils.data import DataLoader, Subset, Dataset
from PIL import Image

from constants import CELEBA_ROOT, CONVERSION_FILE, ATTRIBUTES, CELEBA_HQ_ROOT

# Load original CelebA paths corresponding to CelebA-HQ
conversion_df = pd.read_csv(CONVERSION_FILE, sep='\s+', header=0)
train_files = conversion_df['orig_file'].astype(str).values[28000:] # First 28,000 entries are train files
test_files = conversion_df['orig_file'].astype(str).values[:28000]  # Remaining are test files

# Load attribute data
attr_file = f"{CELEBA_ROOT}/Img/list_attr_celeba_cleaned.txt"
attr_df = pd.read_csv(attr_file,header=None,sep=" ")
attr_df.columns = ATTRIBUTES

# train attribuates
train_attr_df = attr_df[attr_df['filename'].isin(train_files)].reset_index(drop=True)
# test attributes
test_attr_df = attr_df[attr_df['filename'].isin(test_files)].reset_index(drop=True)

# Convert -1 to 0 in attribute dataframes
train_attr_df.replace(-1, 0, inplace=True)

test_attr_df.replace(-1, 0, inplace=True)

#### Select train files

# 250 files from Group 1: female, eyeglasses, blond and have glasses
files_group_1 = train_attr_df[(train_attr_df['Male'] == 0) & (train_attr_df['Blond_Hair'] == 1) & (train_attr_df['Young'] == 1)].sample(n=250, random_state=42)
# 250 files from Group 2: male, old, brown hair and no glasses
files_group_2 = train_attr_df[(train_attr_df['Male'] == 1) & (train_attr_df['Blond_Hair'] == 0) & (train_attr_df['Young'] == 0)].sample(n=250, random_state=42)

# Map CelebA filenames to CelebA-HQ filenames using the conversion file
conversion_df = pd.read_csv(CONVERSION_FILE, sep='\s+', header=0)
conversion_map = dict(zip(conversion_df['orig_file'], conversion_df['idx'].astype(str) + ".jpg"))

# Update train files with full paths to CelebA-HQ images
output_file = "selected_celeba_hq_train.txt"
columns = ["filename", "male", "Young", "blond"]

# Write the rows directly for the two groups
with open(output_file, "w") as f:
    f.write(",".join(columns) + "\n")
    for _, row in files_group_1.iterrows():
        hq_filename = conversion_map[row['filename']]
        f.write(f"{CELEBA_HQ_ROOT}/test/images/{hq_filename},0,1,1\n")
    for _, row in files_group_2.iterrows():
        hq_filename = conversion_map[row['filename']]
        f.write(f"{CELEBA_HQ_ROOT}/test/images/{hq_filename},1,0,0\n")

#### Generate annotation for test files

# Write all test files to a txt file with specified columns and format
output_file_test = "all_celeba_hq_test.txt"
columns_test = ["filename", "male", "young", "blond"]

# Write all rows from the test attributes dataframe
with open(output_file_test, "w") as f:
    f.write(",".join(columns_test) + "\n")
    for _, row in test_attr_df.iterrows():
        hq_filename = conversion_map[row['filename']]
        f.write(f"{CELEBA_HQ_ROOT}/train/images/{hq_filename},{row['Male']},{row['Young']},{row['Blond_Hair']}\n")

#### Get statistics for test set

# Read the test file and count the number of files in each group
def count_groups(file_path):
    df = pd.read_csv(file_path)
    group_counts = df.groupby(["male", "young", "blond"]).size()
    print("Group counts:")
    print(group_counts)

# Call the function to count groups in the test file
print("Groups sizes in test set:")
count_groups("all_celeba_hq_test.txt")
