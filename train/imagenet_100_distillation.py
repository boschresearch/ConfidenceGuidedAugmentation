import os
import timm
import torch
import torch.distributed as dist
import argparse
import socket


from torch.nn.parallel import DistributedDataParallel as DDP
from datetime import datetime
from torch import nn, optim
from utils.arghandler import parse_args

from data.datasets.imagenet.imagenet_dataset import ImageNetDataset, ImageNetAugmentedDataset
from data.datasets.imagenet.imagenet_testloader import create_imagenet_testdataloader
from data.loader.loader_a1 import create_a1_loader

from imagenet.imagenet_edrm_distributed import imagenet_train



def setup_distributed():
    # Set up distributed training environment
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])

    # Always map to the GPUs visible to this process
    visible_gpus = torch.cuda.device_count()
    if visible_gpus == 0:
        raise RuntimeError("No visible CUDA devices! Check CUDA_VISIBLE_DEVICES.")
    else:
        print("Number of visible GPUs: ",visible_gpus)
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend='nccl', init_method='env://')
    return local_rank

def is_main_process():
    return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0

if __name__ == "__main__":
    local_rank = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")
    args = parse_args()

    # write args to output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    local_output_dir = os.path.join(
        args.output_dir,
        args.dataset + "_vit_edrm" + "_" + args.synthetic_augmentation + "_" + args.augmentation +
        f"_lr{args.lr}_wd{args.weight_decay}_{timestamp}"
    )

    if is_main_process():
        # overwrite teacher mode input as the teacher is fixed for ImageNet100 distillation experiments
        # (added for the code release)
        print("Using teacher model: beitv2_base_patch16_224.in1k_ft_in1k")
        args.teacher_model = "beitv2_base_patch16_224"
        args.teacher_pretrained = "in1k_ft_in1k"
        os.makedirs(local_output_dir, exist_ok=True)
        with open(os.path.join(local_output_dir, "training_args.txt"), "w") as f:
            for arg in vars(args):
                f.write(f"{arg}: {getattr(args, arg)}\n")

    # Prepare validation metrics log file
    metrics_log_path = os.path.join(local_output_dir, "validation_metrics.txt")
    if is_main_process():
        if not os.path.exists(metrics_log_path):
            with open(metrics_log_path, "w") as f:
                f.write("epoch,overall_accuracy,mean_group_accuracy,worst_group_accuracy\n")

    # initialize n_classes and normalization constants
    if args.dataset == "imagenet":
        n_classes = 100
        normalization = "ImageNet" # only use ImageNet normalization constants for ImageNet
    else:
        NotImplementedError

    # Load pretrained ViT-T model (from timm)
    if args.student_model == "timm/vit_tiny_patch16_224.augreg_in21k":
        model_id_timm = "timm/vit_tiny_patch16_224.augreg_in21k"

        model = timm.create_model(model_id_timm, pretrained=True, num_classes=n_classes)
        model = model.to(device)
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
    elif args.student_model == "vit_small_patch16_224.augreg_in21k":
        model_id_timm = "vit_small_patch16_224.augreg_in21k"
        
        model = timm.create_model(model_id_timm, pretrained=True, num_classes=n_classes)
        model = model.to(device)
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
    else:
        NotImplementedError

    # Define loss and optimizer that only optimizes trainable (LoRA) params
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Create datasets and dataloaders
    from torch.utils.data.distributed import DistributedSampler
    if args.dataset == "imagenet":
        files_path = "./data/selection/imagenet/imagenet100_subset_top100_spurious.txt"
        if args.synthetic_augmentation == "config_experiments":
            if args.student_model == "timm/vit_tiny_patch16_224.augreg_in21k":
                augmented_files_path = "./data/selection/imagenet/config_files_vitt.txt"
            elif args.student_model == "vit_small_patch16_224.augreg_in21k":
                augmented_files_path = "./data/selection/imagenet/config_files_vits.txt"
            else:
                NotImplementedError
            train_dataset = ImageNetAugmentedDataset(txt_file=files_path, augmented_txt_file=augmented_files_path, alpha=args.alpha)
        else:
            train_dataset = ImageNetDataset(txt_file=files_path)
        val_loader = create_imagenet_testdataloader(normalization=normalization)
    else:
        # NotImplementedError for not implemented datasets
        raise NotImplementedError("This dataset is not implemented.")

    # load train loader with a1 augmentations
    if args.augmentation == "a1":
        if is_main_process(): print("Using A1 augmentations")
        train_loader = create_a1_loader(train_dataset, device, num_classes=n_classes, normalization=normalization)
    else:
        raise ValueError(f"Unknown augmentation type: {args.augmentation}") 
    

    # Load teacher and train
    if args.dataset == "imagenet":
        # load same teacher as vanilla KD
        teacher = timm.create_model('beitv2_base_patch16_224.in1k_ft_in1k', pretrained=True)
        teacher.to(device)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad = False
        # compute mask
        subset_txt = "./data/datasets/imagenet/included_classes.txt"
        # Load class indices
        with open(subset_txt, 'r') as f:
            class_indices = [int(line.strip()) for line in f]
        
        # perform training
        last_acc = imagenet_train(args.epochs, model, teacher, class_indices, train_loader, val_loader, criterion, optimizer, device, validation_interval=args.validation_interval, metrics_log_path=metrics_log_path)
        print("Training complete. Last validation accuracy:", last_acc)
    else:
        # NotImplementedError for not implemented datasets
        NotImplementedError

    # Save final model checkpoint (only on main process)
    if is_main_process():
        final_ckpt_path = os.path.join(local_output_dir, "model_final.pth")
        torch.save({
            "epoch": args.epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "args": vars(args),
        }, final_ckpt_path)
        print(f"Saved final checkpoint to: {final_ckpt_path}")