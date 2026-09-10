import os
import pandas as pd
import glob

from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

class SpucoBirdsTestDataset(Dataset):
    """
    A PyTorch Dataset for the test set of the SpuCo Birds dataset, which includes images and corresponding annotations.
    """

    def __init__(self, basepath, transform=None):
        """
        Args:
            txt_file (str): Path to the .txt file containing image paths.
            transform (callable, optional): Optional transform to be applied on an image.
        """
        self.transform = transform
        
        self.image_paths = []
        self.labels = []
        self.backgrounds = []
        
        
        landbirds_land_path = os.path.join(basepath, "landbirds","land")
        landbirds_water_path = os.path.join(basepath, "landbirds","water")
        waterbirds_land_path = os.path.join(basepath, "waterbirds","land")
        waterbirds_water_path = os.path.join(basepath, "waterbirds","water")
        
        landbirds_land_files = glob.glob(os.path.join(landbirds_land_path, "*.jpg"))
        landbirds_water_files = glob.glob(os.path.join(landbirds_water_path, "*.jpg"))
        waterbirds_land_files = glob.glob(os.path.join(waterbirds_land_path, "*.jpg"))
        waterbirds_water_files = glob.glob(os.path.join(waterbirds_water_path, "*.jpg"))
        
        for i in range(len(landbirds_land_files)):
            self.image_paths.append(landbirds_land_files[i])
            self.labels.append(0)
            self.backgrounds.append(0)
        
        for i in range(len(landbirds_water_files)):
            self.image_paths.append(landbirds_water_files[i])
            self.labels.append(0)
            self.backgrounds.append(1)
        
        for i in range(len(waterbirds_land_files)):
            self.image_paths.append(waterbirds_land_files[i])
            self.labels.append(1)
            self.backgrounds.append(0)
        
        for i in range(len(waterbirds_water_files)):
            self.image_paths.append(waterbirds_water_files[i])
            self.labels.append(1)
            self.backgrounds.append(1)
            
    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        background = self.backgrounds[idx]

        # Load image
        image = Image.open(img_path).convert("RGB")

        # Apply transformations
        if self.transform:
            image = self.transform(image)

        return image, label, background

def create_spuco_birds_testdataloader(basepath = "./datasets/spuco/spuco_birds/test", normalization="CLIP"):
    """
    Creates a DataLoader for the SpuCo Birds test set. 
    """
    if normalization=="ImageNet":
        transform_test = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        transform_test = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711])
        ])

    test_dataset = SpucoBirdsTestDataset(basepath, transform=transform_test)
    return DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
