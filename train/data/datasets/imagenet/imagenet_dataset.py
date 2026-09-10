import os
import random

from PIL import Image
from torch.utils.data import Dataset

class ImageNetDataset(Dataset):
    """ImageNet subset dataset loaded from a text file."""

    def __init__(self, txt_file="./data/selection/imagenet/imagenet100_subset_top100_spurious.txt", transform=None):
        """Load image paths and labels from `<image_path> <class_id>` lines."""
        self.transform = transform

        # Read file paths and class names from the text file
        with open(txt_file, 'r') as f:
            lines = f.readlines()

        # Extract image paths
        self.image_paths = [line.split(" ")[0].strip() for line in lines]

        # Extracl labes
        self.labels = [int(line.split(" ")[1].strip()) for line in lines]

    def __len__(self):
        """Returns the number of samples."""
        return len(self.image_paths)

    def __getitem__(self, idx):
        """Returns image and class_id for the given index."""
        img_path = self.image_paths[idx]
        class_id = self.labels[idx]

        # Load image
        image = Image.open(img_path).convert("RGB")

        # Apply transformations
        if self.transform:
            image = self.transform(image)

        return image, class_id
    

class ImageNetAugmentedDataset(Dataset):
    """ImageNet dataset that randomly mixes in augmented samples."""

    def __init__(self, 
                 txt_file="./data/selection/imagenet/imagenet100_subset_top100_spurious.txt",
                 augmented_txt_file="./data/selection/imagenet/config_files_vitt.txt", 
                 alpha=0.5,
                 transform=None):
        """Load base and augmented manifests; `alpha` controls augmentation sampling."""
        self.transform = transform
        self.alpha = alpha

        with open(txt_file, 'r') as f:
            lines = f.readlines()

        # Extract image paths and labels
        self.file_list = [line.split(" ")[0].strip() for line in lines]
        self.label_list = [int(line.split(" ")[1].strip()) for line in lines]

        with open(augmented_txt_file, 'r') as f:
            augmented_lines = f.readlines()

        # Extract image paths and labels
        self.augmented_file_list = [','.join(augmented_line.split(",")[:-1]).strip() for augmented_line in augmented_lines]
        self.augmented_label_list = [int(augmented_line.split(",")[-1].strip()) for augmented_line in augmented_lines]

        print("Total samples in ImageNet Dataset:", len(self.file_list))
        print("Total samples in Augmented ImageNet Dataset:", len(self.augmented_file_list))
            
    def __len__(self):
        """Return number of base samples."""
        return len(self.file_list)

    def __getitem__(self, idx):
        """Returns image and label, sampling augmented data with probability `alpha`."""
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
            image = Image.open(self.file_list[idx]).convert("RGB")
            label = self.label_list[idx]
        if self.transform:
            image = self.transform(image)
        return image, label