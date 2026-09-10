import os
import pandas as pd

from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

class CelebAHQTestDataset(Dataset):
    """
    A PyTorch Dataset for loading CelebA-HQ images and their annotations as testset.
    """
    def __init__(self, annotations_file, transform=None):
        """
        Args:
            annotations_file: path to the txt file containing the image paths and labels.
            transform: optional transform to be applied on a sample.
        """

        self.data = pd.read_csv(annotations_file)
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
        young = row['young']
        blond = row['blond']
        return image, label, young, blond

def create_celeba_hq_testdataloader(annotations_file="./data/selection/celeba/all_celeba_hq_test.txt", normalization="CLIP"):
    """
    Creates a testloader for the CelebA-HQ dataset using a file list as input.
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

    test_dataset = CelebAHQTestDataset(annotations_file, transform=transform_test)
    return DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
