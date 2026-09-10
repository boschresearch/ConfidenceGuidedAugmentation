import os
import pandas as pd
import glob
import random

from PIL import Image
from torch.utils.data import Dataset
from natsort import natsorted

from utils.datasets.inet_classes import IN100_class_names

class BARDataset(Dataset):
    """
    A PyTorch Dataset for loading BAR images and their corresponding labels.

    Args:
        annotations_file (str): Path to the CSV file containing image file paths and labels.
        transform (callable, optional): Optional transform to be applied on a sample.

    Attributes:
        data (pd.DataFrame): DataFrame containing the annotations loaded from the CSV file.
        transform (callable): Transformations to apply to the images. Default is None.

    Methods:
        __len__(): Returns the total number of samples in the dataset.
        __getitem__(idx): Retrieves the image and label at the specified index.

    Returns:
        tuple: (image, label) where image is an image (transformed if transform is not None) and 
        label is the corresponding attribute (e.g., 'male').
    """
    def __init__(self, 
                file_list="../train/data/selection/BAR/bar_6x100_train_files.txt", 
                transform=None, 
                return_path=False):
        """
        Args:
            basepath (str): Path to the folder containing the dataest.
            transform (callable, optional): Optional transform to be applied on a sample.
        Attributes:
            data (pandas.DataFrame): DataFrame containing the loaded annotations.
            transform (callable, optional): Transform to be applied on a sample.
        """
        self.return_path = return_path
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

    def return_classnames(self):
        return ["climber","diver", "fisher", "pole vaulter", "motorsports race", "thrower"]

    def __getitem__(self, idx):
        image = Image.open(self.file_list[idx]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label = self.label_list[idx]
        if self.return_path:
            return image, label, self.file_list[idx]
        else:
            return image, label
        
class SpuCoBirdsDataset(Dataset):
    """
    A PyTorch Dataset for loading SpuCo Birds images and their corresponding labels.

    Args:
        annotations_file (str): Path to the CSV file containing image file paths and labels.
        transform (callable, optional): Optional transform to be applied on a sample.

    Attributes:
        data (pd.DataFrame): DataFrame containing the annotations loaded from the CSV file.
        transform (callable): Transformations to apply to the images. Default is None.

    Methods:
        __len__(): Returns the total number of samples in the dataset.
        __getitem__(idx): Retrieves the image and label at the specified index.

    Returns:
        tuple: (image, label) where image is an image (transformed if transform is not None) and 
        label is the corresponding attribute (e.g., 'male').
    """
    def __init__(self, file_list="../train/data/selection/spuco_birds/train_split.txt", transform=None, return_path=False):
        """
        Args:
            annotations_file (str): Path to the txt file containing the image paths.
            transform (callable, optional): Optional transform to be applied on a sample.
        Attributes:
            data (pandas.DataFrame): DataFrame containing the loaded annotations.
            transform (callable, optional): Transform to be applied on a sample.
        """
        print("Loading SpuCo Birds Dataset from:", file_list)
        self.file_list = file_list
        self.transform = transform
        self.return_path = return_path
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
        return len(self.file_list)

    def __getitem__(self, idx):
        image = Image.open(self.file_list[idx]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = self.label_list[idx]
        if self.return_path:
            return image, label, self.file_list[idx]
        else:
            return image, label

    def return_classnames(self):
        return ["landbird","waterbird"]
    
class CelebAHQDataset(Dataset):
    """
    A PyTorch Dataset for loading CelebA-HQ images and their corresponding labels.

    Args:
        annotations_file (str): Path to the CSV file containing image file paths and labels.
        transform (callable, optional): Optional transform to be applied on a sample.

    Attributes:
        data (pd.DataFrame): DataFrame containing the annotations loaded from the CSV file.
        transform (callable): Transformations to apply to the images. Default is None.

    Methods:
        __len__(): Returns the total number of samples in the dataset.
        __getitem__(idx): Retrieves the image and label at the specified index.

    Returns:
        tuple: (image, label) where image is an image (transformed if transform is not None) and 
        label is the corresponding attribute (e.g., 'male').
    """
    def __init__(self, annotations_file="../train/data/selection/celeba/selected_celeba_hq_train.txt", transform=None, return_path=False):
        """
        Initializes the dataset by loading annotations from a CSV file.
        Args:
            annotations_file (str): Path to the CSV file containing dataset annotations.
            transform (callable, optional): Optional transform to be applied on a sample.
        Attributes:
            data (pandas.DataFrame): DataFrame containing the loaded annotations.
            transform (callable, optional): Transform to be applied on a sample.
        """

        self.data = pd.read_csv(annotations_file)
        self.transform = transform
        self.return_path = return_path

    def __len__(self):
        """ Returns the total number of samples in the dataset. """
        return len(self.data)
    
    def return_classnames(self):
        return ["female face","male face"]

    def __getitem__(self, idx):
        """ Retrieves the image and label at the specified index. """
        row = self.data.iloc[idx]
        img_path = row['filename']
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = row['male']
        if self.return_path:
            return image, label, img_path
        else:
            return image, label

class ImageNetDataset(Dataset):
    def __init__(self, txt_file="../train/data/selection/imagenet/imagenet100_subset_top100_spurious.txt", transform=None, return_path=False):
        """
        Args:
            txt_file (str): Path to the .txt file containing image paths.
            transform (callable, optional): Optional transform to be applied on an image.
        """
        self.transform = transform

        # Read file paths and class names from the text file
        with open(txt_file, 'r') as f:
            lines = f.readlines()

        # Extract class names and image paths
        self.image_paths = [line.split(" ")[0].strip() for line in lines]
        self.class_names = [os.path.basename(os.path.dirname(path)) for path in self.image_paths]

        # Create a sorted list of unique class names to generate class IDs
        self.class_to_id = {class_name: idx for idx, class_name in enumerate(sorted(set(self.class_names)))}
        # Assign class labels based on sorted class names
        self.labels = [self.class_to_id[class_name] for class_name in self.class_names]

    def __len__(self):
        return len(self.image_paths)
    
    def return_classnames(self):
        return IN100_class_names

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        class_id = self.labels[idx]

        # Load image
        image = Image.open(img_path).convert("RGB")

        # Apply transformations
        if self.transform:
            image = self.transform(image)

        return image, class_id
    
class LargerSpuCoBirdsDataset(Dataset):
    """
    A PyTorch Dataset for loading SpuCo Birds images and their corresponding labels.

    Args:
        annotations_file (str): Path to the CSV file containing image file paths and labels.
        transform (callable, optional): Optional transform to be applied on a sample.

    Attributes:
        data (pd.DataFrame): DataFrame containing the annotations loaded from the CSV file.
        transform (callable): Transformations to apply to the images. Default is None.

    Methods:
        __len__(): Returns the total number of samples in the dataset.
        __getitem__(idx): Retrieves the image and label at the specified index.

    Returns:
        tuple: (image, label) where image is an image (transformed if transform is not None) and 
        label is the corresponding attribute (e.g., 'male').
    """
    def __init__(self, file_list="../train/data/selection/spuco_birds/ablations/train_split_larger.txt", transform=None, return_path=False):
        """
        Args:
            annotations_file (str): Path to the txt file containing the image paths.
            transform (callable, optional): Optional transform to be applied on a sample.
        Attributes:
            data (pandas.DataFrame): DataFrame containing the loaded annotations.
            transform (callable, optional): Transform to be applied on a sample.
        """
        print("Loading SpuCo Birds Dataset from:", file_list)
        self.file_list = file_list
        self.transform = transform
        self.return_path = return_path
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
        return len(self.file_list)

    def __getitem__(self, idx):
        image = Image.open(self.file_list[idx]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = self.label_list[idx]
        if self.return_path:
            return image, label, self.file_list[idx]
        else:
            return image, label

    def return_classnames(self):
        return ["landbird","waterbird"]
    
class PetsDataset(Dataset):
    """
    A PyTorch Dataset for loading BAR images and their corresponding labels.

    Args:
        annotations_file (str): Path to the CSV file containing image file paths and labels.
        transform (callable, optional): Optional transform to be applied on a sample.

    Attributes:
        data (pd.DataFrame): DataFrame containing the annotations loaded from the CSV file.
        transform (callable): Transformations to apply to the images. Default is None.

    Methods:
        __len__(): Returns the total number of samples in the dataset.
        __getitem__(idx): Retrieves the image and label at the specified index.

    Returns:
        tuple: (image, label) where image is an image (transformed if transform is not None) and 
        label is the corresponding attribute (e.g., 'male').
    """
    def __init__(self, 
                file_list="../train/data/selection/pets/train_5shot.txt", 
                transform=None, 
                return_path=False):
        """
        Args:
            basepath (str): Path to the folder containing the dataest.
            transform (callable, optional): Optional transform to be applied on a sample.
        Attributes:
            data (pandas.DataFrame): DataFrame containing the loaded annotations.
            transform (callable, optional): Transform to be applied on a sample.
        """
        self.return_path = return_path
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

    def return_classnames(self):
        return ["abyssinian","american bulldog","american pit bull terrier","basset hound","beagle","bengal","birman","bombay","boxer","british shorthair","chihuahua","egyptian mau","english cocker spaniel","english setter","german shorthaired","great pyrenees","havanese","japanese chin","keeshond","leonberger","maine coon","miniature pinscher","newfoundland","persian","pomeranian","pug","ragdoll","russian blue","saint bernard","samoyed","scottish terrier","shiba inu","siamese","sphynx","staffordshire bull terrier","wheaten terrier","yorkshire terrier"]

    def __getitem__(self, idx):
        image = Image.open(self.file_list[idx]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label = self.label_list[idx]
        if self.return_path:
            return image, label, self.file_list[idx]
        else:
            return image, label
    
def get_dataset(dataset_name, transform=None, return_path=False):
    if dataset_name == "bar":
        return BARDataset(transform=transform,return_path=return_path)
    elif dataset_name == "spuco_birds":
        return SpuCoBirdsDataset(transform=transform,return_path=return_path)
    elif dataset_name == "celeba":
        return CelebAHQDataset(transform=transform,return_path=return_path)
    elif dataset_name == "imagenet":
        return ImageNetDataset(transform=transform,return_path=return_path)
    elif dataset_name == "spuco_birds_larger":
        return LargerSpuCoBirdsDataset(transform=transform,return_path=return_path)
    elif dataset_name == "pets":
        return PetsDataset(transform=transform,return_path=return_path)
    else:
        raise ValueError(f"Dataset {dataset_name} not recognized.")
