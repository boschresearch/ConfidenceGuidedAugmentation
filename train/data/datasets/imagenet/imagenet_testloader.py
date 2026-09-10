import os
import pandas as pd
import glob

from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

# subset classes for IN-100 in synset form
synset_subclasses = ['n01440764', 'n01484850', 'n03124170', 'n03125729', 'n03160309', 'n01537544', 'n03218198', 'n03255030', 'n03344393', 'n01687978', 'n03355925', 'n01698640', 'n03388183', 'n03393912', 'n01737021', 'n03447447', 'n03476991', 'n03482405', 'n01795545', 'n01796340', 'n01797886', 'n03492542', 'n01819313', 'n03535780', 'n01824575', 'n01833805', 'n01873310', 'n01882714', 'n03666591', 'n03770439', 'n02066245', 'n03787032', 'n03792782', 'n03814639', 'n03825788', 'n03837869', 'n03840681', 'n03874599', 'n03888605', 'n03908618', 'n03937543', 'n03942813', 'n03958227', 'n03970156', 'n03976657', 'n03983396', 'n03991062', 'n03992509', 'n04019541', 'n04033901', 'n04039381', 'n04044716', 'n04049303', 'n04111531', 'n04116512', 'n04125021', 'n04141076', 'n04162706', 'n04200800', 'n04208210', 'n04209133', 'n04235860', 'n02128385', 'n04251144', 'n04252077', 'n04252225', 'n02134418', 'n02206856', 'n04311174', 'n02231487', 'n04330267', 'n02280649', 'n02281406', 'n02356798', 'n02422106', 'n04467665', 'n02457408', 'n02492660', 'n02500267', 'n02514041', 'n02640242', 'n02641379', 'n04592741', 'n02669723', 'n02776631', 'n02777292', 'n02786058', 'n07697313', 'n02791270', 'n02793495', 'n02807133', 'n02808304', 'n02808440', 'n02823428', 'n02837789', 'n02871525', 'n02916936', 'n02917067', 'n03000247', 'n03000684']


class ImageNetValidationDataset(Dataset):
    """
    A PyTorch Dataset for loading a subset of the ImageNet validation set corresponding to the classes in IN-100.
    """
    def __init__(self, val_dir, transform=None):
        """
        Args:
            val_dir: Path to the validation dataset directory
            transform (callable, optional): Optional transform to be applied on an image.
        """
        self.transform = transform
        self.synset_subclasses = synset_subclasses

        # Create a mapping from synset subclass to index
        self.class_to_id = {synset: idx for idx, synset in enumerate(synset_subclasses)}

        # Get all images in validation set but only from allowed subclasses
        self.image_paths = []
        self.labels = []

        for synset in synset_subclasses:
            class_dir = os.path.join(val_dir, synset)
            if os.path.exists(class_dir):
                images = glob.glob(os.path.join(class_dir, "*.JPEG"))  # Limit to 100 images per class for mini-val
                self.image_paths.extend(images)
                self.labels.extend([self.class_to_id[synset]] * len(images))

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        class_id = self.labels[idx]

        # Load image
        image = Image.open(img_path).convert("RGB")

        # Apply transformations
        if self.transform:
            image = self.transform(image)

        return image, class_id

def create_imagenet_testdataloader(val_dir = "/datasets/ImageNet/ILSVRC2012/images/val", normalization="ImageNet"):
    """
    Creates a DataLoader for a subset of ImageNet validation dataset which has only the images from classes in IN-100.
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

    test_dataset = ImageNetValidationDataset(val_dir, transform=transform_test)
    return DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
