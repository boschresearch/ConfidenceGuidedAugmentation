import os
import pandas as pd
import random
from PIL import Image
from torch.utils.data import Dataset

class CelebAHQDataset(Dataset):
    """
    A PyTorch Dataset for loading a subset of the CelebA-HQ dataset from a file list.
    """
    def __init__(self, file_list="./data/selection/celeba/selected_celeba_hq_train.txt", transform=None):
        """
        Args:
            file_list: path to the txt file containing the image paths and labels.
            transform: optional transform to be applied on a sample.
        """

        self.data = pd.read_csv(file_list)
        self.transform = transform

    def __len__(self):
        """ Returns the total number of samples in the dataset. """
        return len(self.data)

    def __getitem__(self, idx):
        """ Retrieves the image and label at the specified index. """
        row = self.data.iloc[idx]
        img_path = row['filename']
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = row['male']

        return image, label
    

class CelebAHQAugmentedDataset(Dataset):
    """
    A PyTorch Dataset for loading a subset of the CelebA-HQ dataset from a file list and synthetic data augmentations from a second list.
    The real images are replaced with synthetic images by a probability which is an arg.
    """
    def __init__(self, 
                 file_list="./data/selection/celeba/selected_celeba_hq_train.txt", 
                 augmented_file_list="./data/selection/celeba/config_files.txt", 
                 alpha=0.5,
                 transform=None):
        """
        Args:
            file_list: file containing the list of image files and labels.
            augmented_file_list: file containing the list of augmented image files and labels.
            alpha: probability of replacing a real image with a synthetic one.
            transform: optional transform to be applied on a sample.
        """
        self.transform = transform
        self.alpha = alpha

        self.root_dir = file_list
        with open(self.root_dir, "r") as f:
            lines = f.readlines()
        self.file_list = []
        self.label_list = []
        for i, line in enumerate(lines):
            if i>0:
                parts = line.strip().split(",")
                self.file_list.append(str(parts[0]))
                self.label_list.append(int(parts[1]))

        self.augmented_root_dir = augmented_file_list
        with open(self.augmented_root_dir, "r") as f:
            augmented_lines = f.readlines()
        self.augmented_file_list = []
        self.augmented_label_list = []
        for i, augmented_line in enumerate(augmented_lines):
            augmented_parts = augmented_line.strip().split(",")
            self.augmented_file_list.append(str(augmented_parts[0]))
            self.augmented_label_list.append(int(augmented_parts[1]))

    def __len__(self):
        """ Returns the total number of samples in the dataset. """
        return len(self.file_list)

    def __getitem__(self, idx):
        """ Retrieves the image and label at the specified index. Real image is randomly replaced."""
        if random.random() < self.alpha:
            aug_idx = random.randint(0, len(self.augmented_file_list) - 1)
            image = Image.open(self.augmented_file_list[aug_idx]).convert("RGB")
            label = self.augmented_label_list[aug_idx]
        else:
            image = Image.open(self.file_list[idx]).convert("RGB")
            label = self.label_list[idx]
        if self.transform:
            image = self.transform(image)
        return image, label