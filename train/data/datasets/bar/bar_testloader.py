import os
import pandas as pd
import glob

from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

class BARTestDataset(Dataset):
    """
    A PyTorch Dataset for loading BAR images and their corresponding labels as testset.
    """

    def __init__(self,data_root,file_list,transform=None):
        """
        Args:
            data_root: path to the root directory containing the images.
            file_list: path to the .txt file containing image paths and labels.
            transform: optional transform to be applied on an image.
        """
        self.file_list = file_list
        self.transform = transform
        self.image_folder = data_root
        with open(self.file_list, "r") as f:
            lines = f.readlines()
        self.file_list = []
        self.label_list = []
        for line in lines:
            parts = line.strip().split(" ")
            self.file_list.append(os.path.join(self.image_folder, " ".join(parts[:-1])))
            self.label_list.append(int(parts[-1]))
            
    def __len__(self):
        """ Returns the total number of samples in the testset. """
        return len(self.file_list)

    def __getitem__(self, idx):
        """ retrieves image and label at the specified index. """
        image = Image.open(self.file_list[idx]).convert("RGB")
        if self.transform:
            image = self.transform(image)
        label = self.label_list[idx]
        return image, label

def create_bar_testdataloader(data_root="./datasets/BAR/test", # replace this with your actual path
                file_list="./data/selection/BAR/test_files_with_class_indices.txt", 
                normalization="CLIP"):
    """
    Creates a testloader for the BAR dataset using a file list as input.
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
    
    if data_root=="./datasets/BAR/test":
        print("Please manually set the BAR test set root path in create_bar_testdataloader(data_root=YOUR_PATH).")
        
    test_dataset = BARTestDataset(data_root=data_root, file_list=file_list, transform=transform_test)
    return DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
