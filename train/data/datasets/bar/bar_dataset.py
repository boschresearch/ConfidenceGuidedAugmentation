import os
import pandas as pd
import glob
import random

from PIL import Image
from torch.utils.data import Dataset
from natsort import natsorted

class BARDataset(Dataset):
    """
    A PyTorch Dataset for loading a subset of the BAR dataset from a file list.
    """
    def __init__(self, 
                file_list="./data/selection/BAR/config_files.txt", 
                transform=None):
        """
        Args:
            file_list: Path to the file containing the list of image files and labels.
            transform: Optional transform to be applied on a sample.
        Attributes:
            data: DataFrame containing the loaded annotations.
            transform: optional transform to be applied on a sample.
        """
        self.file_list = file_list
        self.transform = transform
        with open(self.file_list, "r") as f:
            lines = f.readlines()
        self.file_list = []
        self.label_list = []
        for line in lines:
            parts = line.strip().split(" ")
            self.file_list.append(" ".join(parts[:-1]))
            self.label_list.append(int(parts[-1]))
            
    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        image = Image.open(self.file_list[idx]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = self.label_list[idx]
        return image, label



class BARAugmentedDataset(Dataset):
    """
    A PyTorch Dataset for loading a subset of the BAR dataset from a file list and synthetic data augmentations from a second list.
    The real images are replaced with synthetic images by a probability which is an arg.
    """
    def __init__(self, 
                file_list="./data/selection/BAR/bar_6x100_train_files.txt", 
                augmented_file_list="./data/selection/BAR/config_files.txt", 
                alpha=0.5,
                transform=None):
        """
        Args:
            file_list: file containing the list of image files and labels.
            augmented_file_list: file containing the list of augmented image files and labels.
            alpha: probability of replacing a real image with a synthetic one.
            transform: optional transform to be applied on a sample.
        """
        self.files = file_list
        self.augmented_files= augmented_file_list
        self.transform = transform
        self.alpha = alpha


        with open(self.files, "r") as f:
            lines = f.readlines()
        self.file_list = []
        self.label_list = []
        for line in lines:
            parts = line.strip().split(" ")
            self.file_list.append(" ".join(parts[:-1]))
            self.label_list.append(int(parts[-1]))

        
        self.augmented_file_list = []
        self.augmented_label_list = []
        with open(self.augmented_files, "r") as f:
            augmented_lines = f.readlines()
        for augmented_line in augmented_lines:
            augmented_parts = augmented_line.strip().split(" ")
            self.augmented_file_list.append(" ".join(augmented_parts[:-1]))
            self.augmented_label_list.append(int(augmented_parts[-1]))
            
    def __len__(self):
        """ Returns the total number of samples in the dataset. """
        return len(self.file_list)

    def __getitem__(self, idx):
        """ Retrieves the image and label at the specified index. Real image is randomly replaced."""
        if random.random() < self.alpha:
            aug_idx = random.randint(0, len(self.augmented_file_list) - 1)
            try:
                image = Image.open(self.augmented_file_list[aug_idx]).convert("RGB")
                label = self.augmented_label_list[aug_idx]
            except Exception as e:
                print(f"Failed to load image: {self.augmented_file_list[aug_idx]}, loading not augmented image instead")
                # resolve to loading not-augmented image
                try:
                    image = Image.open(self.file_list[idx]).convert("RGB")
                    label = self.label_list[idx]
                except Exception as e:
                    print(f"Failed to load image: {self.file_list[idx]}")
                    raise e
        else:
            try:
                image = Image.open(self.file_list[idx]).convert("RGB")
            except Exception as e:
                print(f"Failed to load image: {self.file_list[idx]}")
                raise e
            label = self.label_list[idx]
        if self.transform:
            image = self.transform(image)
        return image, label