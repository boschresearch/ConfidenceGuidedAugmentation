import os
import pandas as pd
import glob
import random

from PIL import Image
from torch.utils.data import Dataset
from natsort import natsorted

class SpuCoBirdsDataset(Dataset):
    """
    A PyTorch Dataset for loading a subset of SpuCo Birds images with labels specified by a txt file.
    """
    def __init__(self, file_list="./data/selection/spuco_birds/train_split.txt", transform=None):
        """
        Args:
            file_list: Path to the txt file containing the image paths and labels.
            transform: Optional transform to be applied on a sample.
        """
        print("Loading SpuCo Birds Dataset from:", file_list)
        self.file_list = file_list
        self.transform = transform
        with open(self.file_list, "r") as f:
            lines = f.readlines()
        self.file_list = []
        self.label_list = []
        for line in lines:
            parts = line.strip().split(",")
            self.file_list.append(parts[0])
            self.label_list.append(int(parts[-1]))
        print("Total samples in SpuCo Birds Dataset:", len(self.file_list))
            
    def __len__(self):
        """ Returns the overall number of images in the dataset. """
        return len(self.file_list)

    def __getitem__(self, idx):
        """ Returns image and label at the specified index. """
        image = Image.open(self.file_list[idx]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = self.label_list[idx]
        return image, label
    


class SpuCoBirdsAugmentedDataset(Dataset):
    """
    A PyTorch Dataset for loading a subset of the SpuCo Birds dataset from a file list and synthetic data augmentations from a second list.
    A real image is replaced with a synthetic image by probability alpha which is an argument.
    """
    def __init__(self, 
                 file_list="./data/selection/spuco_birds/train_split.txt",
                 augmented_file_list="./data/selection/spuco_birds/config_files.txt", 
                 alpha=0.5,
                 transform=None):
        """
        Args:
            file_list: Path to the txt file containing the image paths and labels.
            augmented_file_list: Path to the txt file containing the augmented image paths and labels.
            alpha: Probability of replacing a real image with a synthetic one.
            transform: Optional transform to be applied on a sample.
        """
        print("Loading SpuCo Birds Dataset from:", file_list)
        self.file_list = file_list
        self.augmented_file_list = augmented_file_list
        self.transform = transform
        self.alpha = alpha
        print("Fraction of synthetic data is: ", self.alpha)

        with open(self.file_list, "r") as f:
            lines = f.readlines()
        self.file_list = []
        self.label_list = []
        for line in lines:
            parts = line.strip().split(",")
            self.file_list.append(parts[0])
            self.label_list.append(int(parts[-1]))

        with open(self.augmented_file_list, "r") as f:
            augmented_lines = f.readlines()
        self.augmented_file_list = []
        self.augmented_label_list = []
        for line in augmented_lines:
            parts = line.strip().split(",")
            self.augmented_file_list.append(parts[0])
            self.augmented_label_list.append(int(parts[-1]))

        print("Total samples in SpuCo Birds Dataset:", len(self.file_list))
        print("Total samples in Augmented SpuCo Birds Dataset:", len(self.augmented_file_list))
            
    def __len__(self):
        """ Returns the overall number of samples in the dataset. """
        return len(self.file_list)

    def __getitem__(self, idx):
        """ Retrieves the image and label at the specified index. Real image is randomly replaced by prob. alpha."""
        decider = random.random()
        if decider < self.alpha:
            aug_idx = random.randint(0, len(self.augmented_file_list) - 1)
            image = Image.open(self.augmented_file_list[aug_idx]).convert("RGB")
            label = self.augmented_label_list[aug_idx]
        else:
            image = Image.open(self.file_list[idx]).convert("RGB")
            label = self.label_list[idx]
        if self.transform:
            image = self.transform(image)
        return image, label