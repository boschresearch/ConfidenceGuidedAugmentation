import math
import torch
import random
import os
import argparse
import torchvision.transforms as transforms
from omegaconf import OmegaConf
from typing import Dict, List, Optional
from dataclasses import dataclass, field
import multiprocessing
from diffusers.utils import load_image

from utils.models import load_classifier
from utils.loss_functions import get_loss_function, calculate_confs
from utils.attribution_with_gradient import ActivationCaption
from utils.plotting_utils import plot_sdxl_turbo
from utils.sdxl_turbo_backprop_pipe import load_diffusion_pipeline, OptimParams, make_loss_dict
from utils.dataloader import get_dataset

@dataclass
class NeuronArgs:
    gpu: int = 0
    diffusion_gpu: Optional[int] = None

    diffusion_model: str = "sdxl_hyper_lora_no_cfg"
    guidance_scale: float = .0
    num_diffusion_steps: int = 1
    ip_adapter_scale: float = 0.9# 0.9 worked best
    n_tries_rejection: int = 3

    seed: int = 0
    n_augmentations: int = 1

    local_rank: int = 0
    world_size: int = 0

    classifier1: str = "aggregated_clip"
    # classifier1: str = "clip"
    # classifier1: str = "imagenet_mask"
    # classifier1: str = "timm_subset"

    classifier2: Optional[str] = "timm_pretrained"

    timm_model_name: Optional[str] = "vit_tiny_patch16_224"

    checkpoint_path: Optional[str] = "./checkpoints/model_final.pth"

    dataset: str = 'spuco_birds'
    # dataset: str = 'celeba'
    # dataset: str = 'bar'
    # dataset: str = 'imagenet'
    prompt_template: str = 'a realistic photo of a '
    

    #augmentation
    num_cutouts: int = 16
    noise_sd: float = 0.005
    linear_idx_start: int = 0

    results_folder: str = './augmentations_turbo/'

    optim_params: OptimParams = field(default_factory=lambda:
        OptimParams()
    )

def setup() -> NeuronArgs:
    default_config: NeuronArgs = OmegaConf.structured(NeuronArgs)
    cli_args = OmegaConf.from_cli()
    config: NeuronArgs = OmegaConf.merge(default_config, cli_args)
    return config

def save_results(confs1, confs2, img_grid, img_idx, idx, og_class, initial_img, loss_scores, class_idx, result_folder, plot_file,
                 prompt):
    to_pil = transforms.ToPILImage()
    min_loss_idx = torch.argmin(torch.FloatTensor(loss_scores['conf'])).item()
    min_loss_img = img_grid[min_loss_idx]
    pil_ours = to_pil(torch.clamp(min_loss_img, 0, 1))
    pil_ours.save(result_folder+"/"+str(og_class)+"/"+"/png/"+f'{idx}_{img_idx}.png')
    title_attributes = {
        f'CL1 {class_idx}:': confs1,
        f'CL2 {class_idx}:': confs2,
    }
    plot_sdxl_turbo(img_grid, title_attributes, plot_file,
         original_image=initial_img, original_title=prompt,
         loss_scores=loss_scores)

def main():
    args = setup()
    if "WORLD_SIZE" in os.environ:
        local_device_rank =  int(os.environ["LOCAL_RANK"])
        args.local_rank = args.local_rank + int(os.environ["LOCAL_RANK"])
        if args.world_size == 0:
            args.world_size = int(os.environ["LOCAL_WORLD_SIZE"])
    else:
        local_device_rank = 0

    device = torch.device(f'cuda:{args.gpu + local_device_rank}')
    diffusion_device = torch.device(f'cuda:{args.diffusion_gpu + local_device_rank}') if args.diffusion_gpu else device
    vae_device = diffusion_device

    if args.dataset == "imagenet":
        from utils.datasets.inet_classes import IDX2NAME
        negative_prompt = None
        negative_prompt_2 = None
        num_classes = 100
    elif args.dataset == "bar":
        from utils.datasets.bar_classes import IDX2NAME
        num_classes = 6
        negative_prompt = "wrong proportion, low res, bad anatomy, worst quality, low quality"
        negative_prompt_2 = "drawing, sketch, smooth, blurry"
        negative_prompt_2 = None
    elif args.dataset == "celeba":
        from utils.datasets.celeba_classes import IDX2NAME
        num_classes = 2
        negative_prompt = "wrong proportion, low res, bad anatomy, worst quality, low quality"
        negative_prompt_2 = "drawing, sketch, smooth, blurry"
    elif args.dataset == "spuco_birds":
        from utils.datasets.spuco_birds_classes import IDX2NAME
        num_classes = 2
        negative_prompt = "wrong proportion, low res, bad anatomy, worst quality, low quality"
        negative_prompt_2 = "drawing, sketch, smooth, blurry"
    else:
        available_datasets = ["imagenet", "bar", "celeba", "spuco_birds"]
        print(f"Dataset '{args.dataset}' is not supported. Available datasets: {available_datasets}")
        raise NotImplementedError()

    print(f'Rank {args.local_rank} / {args.world_size} - VLM GPU: {device} - Diffusion GPU {diffusion_device} - VAE GPU {vae_device}')

    #load classifier
    classifier1 = load_classifier(device, classifier_name=args.classifier1, dataset=args.dataset)
    classifier2 = load_classifier(device, classifier_name=args.classifier2,timm_model_name=args.timm_model_name, checkpoint_path=args.checkpoint_path, num_classes=num_classes) if args.classifier2 else None


    #load diffusion
    pipe, resolution, eta, timesteps = load_diffusion_pipeline(args.diffusion_model, args.num_diffusion_steps, diffusion_device, vae_device,ip_adapter_scale=args.ip_adapter_scale)

    # Define the transformation for the IP adapter image
    pre_crop_size = int(resolution)
    ip_adapter_transform = transforms.Compose([
        transforms.Resize(pre_crop_size),
        transforms.CenterCrop(resolution)
    ])

    result_folder = os.path.join(args.results_folder,args.diffusion_model, args.dataset)
    os.makedirs(result_folder, exist_ok=True)
    inversion_dataset = get_dataset(args.dataset,return_path=True)

    for idx in range(args.linear_idx_start,len(inversion_dataset)):
        for img_idx in range(args.n_augmentations):
            im,og_class,path = inversion_dataset[idx]
            # choose random target class (different from og class)
            target_class = random.choice([cls for cls in range(num_classes) if cls != og_class])
            print("Augmenting image ", path," for target class", IDX2NAME[target_class], "(", target_class,")")
            os.makedirs(result_folder+"/"+str(og_class)+"/pdf", exist_ok=True)
            os.makedirs(result_folder+"/"+str(og_class)+"/png", exist_ok=True)
            png_file = os.path.join(result_folder+"/"+str(og_class)+"/png/"+"/"+f"{idx}_{img_idx}.png")
            plot_file = os.path.join(result_folder+"/"+str(og_class)+"/pdf/"+"/"+f"{idx}_{img_idx}.pdf")
            if os.path.isfile(png_file):
                print("Plot file already exists:", png_file)
                continue

            image_rejected = True
            n_rejection_tries_image = 0
            min_conf_loss = 0.0
            while image_rejected and n_rejection_tries_image < args.n_tries_rejection:
                # setup losses
                losses_dicts = []
                loss_name = 'conf'
                loss_function = get_loss_function(loss_name, classifier1, classifier2)
                losses_dicts.append(make_loss_dict(loss_function,loss_name, 1.0))

                targets_dict = {loss_name: target_class}


                prompt = f'{args.prompt_template} ' + IDX2NAME[target_class]

                # Load and transform the IP adapter image
                ip_adapter_image = load_image(path)
                transformed_ip_adapter_image = ip_adapter_transform(ip_adapter_image)

                generator = torch.Generator(device=diffusion_device)
                # change the seed for different augmentations of the same image for diversity
                generator.manual_seed(img_idx) 
                return_values = pipe(
                    losses_dict=losses_dicts,
                    targets_dict=targets_dict,
                    optim_params=args.optim_params,
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    negative_prompt_2=negative_prompt_2,
                    guidance_scale=args.guidance_scale,
                    height=resolution,
                    width=resolution,
                    ip_adapter_image=transformed_ip_adapter_image,
                    num_inference_steps=args.num_diffusion_steps,
                    eta=eta,
                    generator=generator,
                    timesteps=timesteps
                )
                with torch.no_grad():
                    loss_scores = return_values['loss_scores']
                    min_loss_idx = torch.argmin(torch.FloatTensor(loss_scores['conf'])).item()
                    min_loss = loss_scores['conf'][min_loss_idx]
                    if min_loss<0.05:
                        image_rejected = False
                        print("Image augmentations accepted")
                        with torch.no_grad():
                            img_grid = return_values['imgs']
                            loss_scores = return_values['loss_scores']
                            initial_img = img_grid[0]

                            confs1 = calculate_confs(classifier1, img_grid, device, target_class)
                            confs2 = calculate_confs(classifier2, img_grid, device, target_class)

                            save_results(confs1, confs2, img_grid, img_idx, idx, og_class, initial_img, loss_scores, target_class, result_folder,
                                        plot_file, prompt)
                    else:
                        if n_rejection_tries_image==0 or min_loss<min_conf_loss:
                            print("Saving new image augmentation with lower loss")
                            with torch.no_grad():
                                img_grid = return_values['imgs']
                                loss_scores = return_values['loss_scores']
                                initial_img = img_grid[0]

                                confs1 = calculate_confs(classifier1, img_grid, device, target_class)
                                confs2 = calculate_confs(classifier2, img_grid, device, target_class)

                                save_results(confs1, confs2, img_grid, img_idx, idx, og_class, initial_img, loss_scores, target_class, result_folder,
                                            plot_file, prompt)
                                # set min_conf_loss to current loss value
                                min_loss = min_conf_loss
                        n_rejection_tries_image+=1
                        if n_rejection_tries_image < args.n_tries_rejection:
                            print("Image augmentation rejected, tryinin again with try ("+str(n_rejection_tries_image+1)+" of "+str(args.n_tries_rejection)+")")
                        else:
                            print("Image augmentation not successful, taking best augmentation so far.")



if __name__=="__main__":
    main()