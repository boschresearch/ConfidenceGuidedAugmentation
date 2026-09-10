import os
import numpy as np
import torch
import torchvision.transforms as transforms
import os

from tqdm.auto import tqdm
from dataclasses import dataclass, field
from omegaconf import OmegaConf
from torchvision.datasets import ImageNet
from diffusers import StableDiffusionPipeline
from diffusers import DDIMScheduler

from utils.null_text_inversion import NullInversion
from utils.dataloader import get_dataset


@dataclass
class DatasetInversionArgs:
    resolution: int = 512
    # 20 used for group shift datasets
    # 25 for imagenet since this helped reducing the number of optimizatio steps
    # and improve downstream performance
    num_ddim_steps: int = 20 

    gpu: int = 0

    null_text_steps: int = 50
    guidance_scale: float = 7.5

    results_folder: str = '../augmentations'
    dataset: str = 'spuco_birds'
    images_per_class: int = 250

    linear_idx_start: int = 0

    model_path: str = 'CompVis/stable-diffusion-v1-4'

def setup() -> DatasetInversionArgs:
    default_config: DatasetInversionArgs = OmegaConf.structured(DatasetInversionArgs)
    cli_args = OmegaConf.from_cli()
    config: DatasetInversionArgs = OmegaConf.merge(default_config, cli_args)
    return config


if __name__=="__main__":
    args = setup()
    # using some pre-cropping like for the test transform
    # value taken from https://github.com/M4xim4l/DiG-IN/blob/84ec3f11fc0018afe2138c57d3087027bcbf156a/src/inversion_cub_cars_food.py#L86
    pre_crop_size = int(args.resolution * 1.25) 
    transform = transforms.Compose([transforms.Resize(pre_crop_size), transforms.CenterCrop(args.resolution)])
    inversion_dataset = get_dataset(args.dataset, transform=transform)

    dataset_labels = inversion_dataset.return_classnames()

    if "WORLD_SIZE" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["LOCAL_WORLD_SIZE"])
        args.gpu = local_rank + args.gpu
        print(f'Rank {local_rank} out of {world_size}')
    else:
        local_rank = 0
        world_size = 1

    device = torch.device(f'cuda:{args.gpu}')
    print("Using device: ", device)
    forward_pipe = StableDiffusionPipeline.from_pretrained(args.model_path).to(device)
    forward_pipe.scheduler = DDIMScheduler.from_config(forward_pipe.scheduler.config)
    forward_pipe.safety_checker = lambda images, **kwargs: (images, False)

    null_inversion = NullInversion(forward_pipe, args.num_ddim_steps, args.guidance_scale)

    to_do_list_class_img = []

    for class_idx in range(len(dataset_labels)):
        for i in range(args.images_per_class):
            to_do_list_class_img.append((class_idx, class_idx * args.images_per_class + i))

    if local_rank == 0:
        to_do_list_class_img = tqdm(to_do_list_class_img)

    print("Number of images to invert: ", len(to_do_list_class_img))
    print("Skipping number of images: ", args.linear_idx_start)

    for linear_idx, (target_class, in_idx) in enumerate(to_do_list_class_img):
        if linear_idx < args.linear_idx_start:
            print("Skipping image: ", linear_idx)
            continue
        if world_size > 1:
            current_split_idx = linear_idx % world_size
            if not current_split_idx == local_rank:
                continue

        class_label = dataset_labels[target_class]
        class_folder = os.path.join(args.results_folder,args.dataset, args.model_path, f'{target_class}')

        # make the output folders
        inversion_folder = os.path.join(class_folder, "inversions")
        os.makedirs(inversion_folder, exist_ok=True)
        os.makedirs(os.path.join(inversion_folder, "original"), exist_ok=True)
        os.makedirs(os.path.join(inversion_folder, "latent"), exist_ok=True)
        os.makedirs(os.path.join(inversion_folder, "prompts"), exist_ok=True)
        os.makedirs(os.path.join(inversion_folder, "null_text"), exist_ok=True)

        # if the input is a folder, collect all the images as a list
        null_text_file = os.path.join(inversion_folder, f"null_text/{in_idx}_null_texts.pt")

        if os.path.isfile(null_text_file):
            continue

        prompt_str = f'a realistic photo of a {class_label} in front of a background'

        #load image
        img, _ = inversion_dataset[in_idx]
        img_np = np.array(img)

        (_, x_null_reconstructed), x_inv, null_texts = null_inversion.invert(img_np, prompt_str)


        # save the inversion
        torch.save(torch.stack(null_texts), null_text_file)
        torch.save(x_inv[0], os.path.join(inversion_folder, f"latent/{in_idx}.pt"))
        # save the prompt string
        with open(os.path.join(inversion_folder, f"prompts/{in_idx}_prompt.txt"), "w") as f:
            f.write(prompt_str)

        img.save(os.path.join(inversion_folder, f"original/{in_idx}_original.png"))
