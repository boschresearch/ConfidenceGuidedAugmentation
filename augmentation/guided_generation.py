
import torch
import random
import os
import torchvision.transforms as transforms

from PIL import Image
from torchvision.transforms import ToTensor
from omegaconf import OmegaConf
from typing import List, Optional
from dataclasses import dataclass, field
from diffusers import DDIMScheduler

from utils.models import load_classifier
from utils.sd_backprop_pipe_float16 import StableDiffusionPipelineWithGrad, PromptToPromptParams, MaskBlendParams
from utils.sd_backprop_pipe_float32 import StableDiffusionPipelineWithGrad32
from utils.plotting_utils import plot, plot_attention
from utils.loss_functions import get_loss_function, calculate_confs, make_loss_dict
from utils.parser_utils import CommonArguments
from utils.foreground_segmentation import SegmentationArgs


@dataclass
class OptimParamsClassMixing:
    sgd_steps: int = 10
    sgd_stepsize: float = 0.01
    sgd_optim: str = 'adam'
    sgd_scheduler: Optional[str] = None
    latent_lr_factor: float = 0.1
    conditioning_lr_factor: float = 1.0
    uncond_lr_factor: float = 1.0
    early_stopping_loss: Optional[float] = 0.05
    loss_steps: int = 3
    loss_steps_schedule: str = 'linear'
    solver_order: int = 1
    optimize_latents: bool = True
    optimize_conditioning: bool = True
    per_timestep_conditioning_delta: bool = True
    optimize_uncond: bool = True
    per_timestep_uncond_delta: bool = True
    normalize_gradients: bool = False
    gradient_clipping: Optional[float] = None


@dataclass
class ConfigBlend(MaskBlendParams):
    do_mask_blend: bool = True
    foreground_blend: bool = False
    optimize_mask_blend: bool = False
    initial_mask_blend_schedule: List[str]  = field(default_factory=lambda: [
        'none',
        'threshold_0.3',
    ])
    mask_blend_stepsize: float = 0.05

@dataclass
class ConfigP2P(PromptToPromptParams):
    do_p2p: bool = True
    xa_interpolation_schedule: Optional[List[str]] =  field(default_factory=lambda: [
        'threshold_0.0_0.3',
        'threshold_0.0_0.4',
        'threshold_0.0_0.5',
    ])
    self_interpolation_schedule: Optional[List[str]] = None
    optimize_xa_interpolation_schedule: bool = False
    optimize_self_interpolation_schedule: bool = False
    schedule_stepsize: float = 0.05

@dataclass
class GuidedArgs(CommonArguments):
    gpu: int = 0
    seed: int = 0
    num_images_per_class: int = 250
    n_augmentations: int = 1
    linear_idx_start: int = 0

    classifier1: str = "aggregated_clip" # used for spuco birds
    # classifier1: str = "clip" # used for bar and celeba
    # classifier1: str = "timm_subset" # usef for imagenet-100

    classifier2: Optional[str] = "timm_pretrained"
    timm_model_name: Optional[str] = "vit_tiny_patch16_224"
    checkpoint_path: Optional[str] = "../experiments/imagenet/model_final.pth" # put your auxiliary model path here

    dataset: str = 'spuco_birds'
    # dataset: str = 'celeba'
    # dataset: str = 'bar'
    # dataset: str = 'imagenet' # describes imagenet-100

    prompt_template: str = 'a realistic photo of a'

    target_classes: Optional[List[int]] = None
    select_target_class: str = 'random_p2p'
    early_stopping_confidence: Optional[float] = None

    grad_cam: bool = False

    results_folder: str = './augmentations/'

    results_sub_folder: Optional[str] = None

    solver: str = 'ddim'
    precision: str = 'fp16'
    loss: str = 'conf'
    loss_weight: float = 1.0

    # use same regularizer as DiG-IN
    regularizers: List[str] = field(default_factory=lambda: ["latent_background_l2", "px_background_l2"])
    regularizers_ws: List[float] = field(default_factory=lambda: [25.0, 250.0])

    segmentation_args: SegmentationArgs = SegmentationArgs()
    p2p_params: PromptToPromptParams = ConfigP2P()
    mask_blend_params: MaskBlendParams = ConfigBlend()


def setup() -> GuidedArgs:
    default_config: GuidedArgs = OmegaConf.structured(GuidedArgs)
    cli_args = OmegaConf.from_cli()
    config: GuidedArgs = OmegaConf.merge(default_config, cli_args)
    return config


def main():
    args = setup()

    if "WORLD_SIZE" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["LOCAL_WORLD_SIZE"])
        args.gpu = local_rank + args.gpu
        print(f'Rank {local_rank} out of {world_size}')
    else:
        local_rank = 0
        world_size = 1

    device = torch.device(f'cuda:{args.gpu}')
    to_tensor = transforms.ToTensor()

    if args.dataset == "imagenet":
        from utils.datasets.inet_classes import IDX2NAME
        num_classes = 100
    elif args.dataset == "bar":
        from utils.datasets.bar_classes import IDX2NAME
        num_classes = 6
    elif args.dataset == "celeba":
        from utils.datasets.celeba_classes import IDX2NAME
        num_classes = 2
    elif args.dataset == "spuco_birds" or args.dataset == "spuco_birds_larger":
        from utils.datasets.spuco_birds_classes import IDX2NAME
        num_classes = 2
    elif args.dataset == "pets":
        from utils.datasets.pets_classes import IDX2NAME
        num_classes = 37
    else:
        available_datasets = ["imagenet", "bar", "celeba", "spuco_birds", "spuco_birds_larger", "pets"]
        print(f"Dataset '{args.dataset}' is not supported. Available datasets: {available_datasets}")
        raise NotImplementedError()

    if args.target_classes:
        class_sort_idcs = torch.LongTensor(args.target_classes)
    else:
        class_sort_idcs = torch.arange(0, num_classes, dtype=torch.long)

    loss = args.loss

    if args.precision == 'fp16':
        pipe = StableDiffusionPipelineWithGrad.from_pretrained(args.model_path, torch_dtype=torch.float16, variant="fp16")
    elif args.precision == 'fp32':
        pipe = StableDiffusionPipelineWithGrad32.from_pretrained(args.model_path)
    else:
        raise NotImplementedError(f"Precision '{args.precision}' is not supported.")

    if args.solver == 'ddim':
        pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    else:
        raise NotImplementedError()

    if args.use_double:
        pipe.convert_to_double()

    pipe.to(device)

    classifier = load_classifier(device, classifier_name=args.classifier1, dataset=args.dataset)
    classifier2 = load_classifier(device, classifier_name=args.classifier2,timm_model_name=args.timm_model_name, checkpoint_path=args.checkpoint_path, num_classes=num_classes) if args.classifier2 else None

    torch.manual_seed(args.seed) # initial seed

    to_pil = transforms.ToPILImage()


    result_folder_pre = args.results_folder
    print(f'Writing results to: {result_folder_pre}')

    os.makedirs(result_folder_pre, exist_ok=True)
    with open(os.path.join(result_folder_pre, 'config.yaml'), "w") as f:
        OmegaConf.save(args, f)

    for class_i, class_idx in enumerate(class_sort_idcs):
        class_idx = class_idx.item()

        result_folder_postfix = f'{class_idx}'
        result_folder = os.path.join(result_folder_pre, result_folder_postfix, f"{args.n_augmentations}x_augments")

        os.makedirs(os.path.join(result_folder, "sd"), exist_ok=True)
        os.makedirs(os.path.join(result_folder, "config"), exist_ok=True)
        os.makedirs(os.path.join(result_folder, "pdf"), exist_ok=True)
        os.makedirs(os.path.join(result_folder, "num_steps"), exist_ok=True)
        os.makedirs(os.path.join(result_folder, "attention"), exist_ok=True)

        for img_idx in range(args.num_images_per_class):
            print("img_idx: ", img_idx)



            linear_idx = img_idx + class_i * args.num_images_per_class
            if world_size > 1:
                current_split_idx = linear_idx % world_size
                if not current_split_idx == local_rank:
                    continue

            if linear_idx < args.linear_idx_start:
                print("Skipping image: ", linear_idx)
                continue

            original_img = Image.open(args.results_folder+"/"+str(class_idx)+"/inversions/original/"+str(linear_idx)+'_original.png')
            original_tensor = to_tensor(original_img).to(device)
            null_texts_embeddings = torch.load(args.results_folder+"/"+str(class_idx)+"/inversions/null_text/"+str(linear_idx)+"_null_texts.pt", map_location='cpu')
            latent = torch.load(args.results_folder+"/"+str(class_idx)+"/inversions/latent/"+str(linear_idx)+".pt", map_location='cpu')[None, :]
            
            for j in range(args.n_augmentations):
                if args.select_target_class == "random_p2p":
                    og_class = class_idx
                    # target_class = random.randint(0, num_classes - 1)
                    # constrain the target class to be different from the original class
                    target_class = random.choice([cls for cls in range(num_classes) if cls != og_class])
                    target_label = IDX2NAME[target_class]
                    og_target_label = IDX2NAME[og_class]
                    prompt_str = f'{args.prompt_template} {og_target_label} in front of a background'
                    #setup losses
                    losses_dicts = []
                    loss_function = get_loss_function(loss, classifier, classifier2=classifier2)
                    losses_dicts.append(make_loss_dict(loss_function, args.loss, args.loss_weight))
                    regularizers = args.regularizers
                    reg_weights = args.regularizers_ws
                    optimization_parameters = OptimParamsClassMixing()
                    # prompt-to-prompt params
                    p2p_replacements = (og_target_label, target_label) if args.select_target_class == "random_p2p" else None
                    p2p_params = ConfigP2P() # if args.select_target_class == "random_p2p" else None # only do p2p for random target class
                    prompt_foreground_key_words = [word for word in og_target_label.split()]
                    segmentation_args = args.segmentation_args
                    mask_blend_params = args.mask_blend_params
                    assert len(regularizers) == len(reg_weights)
                    regularizers_weights = {}
                    reg_string = ''
                    for reg_name, reg_w in zip(regularizers, reg_weights):
                        regularizers_weights[reg_name] = reg_w
                        reg_string += f'_{reg_name}_{reg_w}'
                else:
                    # here it's possible to add different sampling strategies for the selecting the target class
                    NotImplementedError

                torch.manual_seed(args.seed + linear_idx * args.n_augmentations + j) # change seeds for diversity
                if args.dataset != "imagenet":
                    # Add small noise to latent for diversity across augmentations of the same image
                    latent_noised = latent + 0.05 * torch.randn_like(latent)
                else:
                    # for ImageNet we only performed experiments with 1 augmentation per image and skipped this
                    latent_noised = latent
                out_file_pth = os.path.join(result_folder, f'pdf/{linear_idx}_{j}.pdf')
                if os.path.isfile(out_file_pth):
                    print("Augmentation exists already: ", out_file_pth)
                    continue
                print("img_idx: ", img_idx)
                print("linear_idx: ", linear_idx)
                print("class_i: ", class_i)
                print("result_folder: ", result_folder)
                targets_dict = {args.loss: target_class}
                return_values = pipe(targets_dict,
                                    starting_img=original_tensor,
                                    losses_dict=losses_dicts,
                                    # regularization
                                    regularizers_weights=regularizers_weights,
                                    # optim params,
                                    optim_params=optimization_parameters,
                                    null_text_embeddings=null_texts_embeddings,
                                    # segmentation based regularizers
                                    prompt_foreground_key_words=prompt_foreground_key_words,
                                    segmentation_args=segmentation_args,
                                    #Prompt-To-Prompt params
                                    p2p_params=p2p_params,
                                    p2p_replacements=p2p_replacements,
                                    # Mask-blend params
                                    mask_blend_params=mask_blend_params,
                                    # SD params
                                    height=args.resolution, width=args.resolution,
                                    num_inference_steps=args.num_ddim_steps,
                                    guidance_scale=args.guidance_scale,
                                    latents=latent_noised,
                                    prompt=prompt_str)

                img_grid = return_values['imgs']
                loss_scores = return_values['loss_scores']
                regularizer_scores = return_values['regularizer_scores']
                num_steps = torch.FloatTensor(loss_scores['total']).shape[0]
                with open(os.path.join(result_folder, "num_steps", f"{img_idx}_{j}.txt"), "w") as f:
                    f.write(str(num_steps))


                confs, preds = calculate_confs(classifier, img_grid, device, target_class=target_class, return_predictions=True)
                max_class_name_length = 1024
                if len(target_label) > max_class_name_length:
                    title_attribute = target_label[:max_class_name_length] + '.'
                else:
                    title_attribute = target_label
                title_attributes = {f'C1 - {title_attribute}': confs}

                if classifier2 is not None:
                    confs2, preds2 = calculate_confs(classifier2, img_grid, device, target_class=target_class,
                                                return_predictions=True)
                    title_attributes[f'C2 - {title_attribute}'] = confs2

                min_loss_idx = torch.argmin(torch.FloatTensor(loss_scores['conf'])).item()

                min_loss_img = img_grid[min_loss_idx]
                pil_sd = to_pil(torch.clamp(img_grid[0], 0, 1))
                pil_sd.save(os.path.join(result_folder, f'sd/{linear_idx}_{j}_sd.png'))
                pil_ours = to_pil(torch.clamp(min_loss_img, 0, 1))
                pil_ours.save(os.path.join(result_folder, f'config/{linear_idx}_{j}_config.png'))
                plot(None, None, img_grid, title_attributes,
                    os.path.join(result_folder, f'pdf/{linear_idx}_{j}.pdf'), loss_scores=loss_scores,
                    regularizer_scores=regularizer_scores)

                # # Free GPU memory
                # losses_dicts = []
                # losses_dicts.append(make_loss_dict(loss_function, args.loss, args.loss_weight))
                del img_grid
                del loss_scores
            # Free more GPU memory
            del original_img
            del original_tensor
            del null_texts_embeddings
            del latent
            torch.cuda.empty_cache()

if __name__=="__main__":
    main()