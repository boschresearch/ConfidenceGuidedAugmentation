import os
import timm
import torch
import open_clip

from datetime import datetime
from torch import nn, optim
from utils.arghandler import parse_args

from data.datasets.bar.bar_dataset import BARDataset, BARAugmentedDataset
from data.datasets.bar.bar_testloader import create_bar_testdataloader
from data.datasets.pets.pets_dataset import PetsDataset, PetsAugmentedDataset
from data.datasets.pets.pets_testloader import create_pets_testdataloader
from data.datasets.spuco_birds.spuco_birds_dataset import SpuCoBirdsDataset, SpuCoBirdsAugmentedDataset
from data.datasets.spuco_birds.spuco_birds_testloader import create_spuco_birds_testdataloader
from data.datasets.celeba_hq.celeba_hq_dataset import CelebAHQDataset, CelebAHQAugmentedDataset
from data.datasets.celeba_hq.celeba_hq_testloader import create_celeba_hq_testdataloader
from data.loader.loader_a1 import create_a1_loader
from data.loader.loader_basic import create_basic_loader
from data.loader.loader_very_basic import create_very_basic_loader
from data.loader.loader_aa import create_aa_loader
from data.loader.loader_mixup import create_mixup_loader
from data.loader.loader_cutmix import create_cutmix_loader


from bar.bar_edrm import BAR_LABELS,bar_train
from pets.pets_edrm import PETS_LABELS,pets_train
from celeba_hq.celeba_edrm import CELEBA_LABELS, celeba_train
from spuco_birds.spuco_edrm import spuco_train
from spuco_birds.aggregated_clip_teacher import SpuCoBirdsCLIPTeacher


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    args = parse_args()

    # write args to output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    local_output_dir = os.path.join(
        args.output_dir,
        args.dataset + "_vit_t_edrm" + "_" + args.synthetic_augmentation + "_" + args.augmentation +
        f"_lr{args.lr}_wd{args.weight_decay}_{timestamp}"
    )
    os.makedirs(local_output_dir, exist_ok=True)
    with open(os.path.join(local_output_dir, "training_args.txt"), "w") as f:
        for arg in vars(args):
            f.write(f"{arg}: {getattr(args, arg)}\n")

    # Prepare validation metrics log file
    metrics_log_path = os.path.join(local_output_dir, "validation_metrics.txt")
    if not os.path.exists(metrics_log_path):
        with open(metrics_log_path, "w") as f:
            f.write("epoch,overall_accuracy,mean_group_accuracy,worst_group_accuracy\n")

    # initialize n_classes and normalization constants
    if args.dataset == "bar":
        n_classes = 6
        normalization = "CLIP"
        batchsize = 128
    elif args.dataset == "pets":
        n_classes = 37
        normalization = "CLIP"
        batchsize = 64
    else:
        n_classes = 2
        normalization = "CLIP"
        batchsize = 128

    # Load pretrained ViT-T model (from timm)
    model_id_timm = args.student_model
    print("Student model architecture is: ", model_id_timm)
    model = timm.create_model(model_id_timm, pretrained=True, num_classes=n_classes)
    if args.student_model_checkpoint != "None":
        state_dict = torch.load(args.student_model_checkpoint)
        model.load_state_dict(state_dict["model_state_dict"])
    model = model.to(device)

    # Define loss and optimizer, use constant lr
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Create datasets and dataloaders
    if args.dataset == "bar":
        files_path="./data/selection/BAR/bar_6x100_train_files.txt"
        if args.synthetic_augmentation == "config":
            augmented_files_path = "./data/selection/BAR/config_files.txt"
            train_dataset = BARAugmentedDataset(file_list=files_path, augmented_file_list=augmented_files_path, alpha=args.alpha)
        else:
            if args.synthetic_augmentation_txt_file!="":
                # when manually parsing the txt with the augmented images
                train_dataset = BARAugmentedDataset(file_list=files_path, augmented_file_list=args.synthetic_augmentation_txt_file, alpha=args.alpha)
            else:
                train_dataset = BARDataset(file_list=files_path)
        val_loader = create_bar_testdataloader(normalization=normalization)
    elif args.dataset == "spuco_birds":
        files_path = "./data/selection/spuco_birds/train_split.txt"
        if args.synthetic_augmentation == "config":
            augmented_files_path = "./data/selection/spuco_birds/config_files.txt"
            train_dataset = SpuCoBirdsAugmentedDataset(file_list=files_path, augmented_file_list=augmented_files_path, alpha=args.alpha)
        else:
            if args.synthetic_augmentation_txt_file!="":
                # when manually parsing the txt with the augmented images
                train_dataset = SpuCoBirdsAugmentedDataset(file_list=files_path, augmented_file_list=args.synthetic_augmentation_txt_file, alpha=args.alpha)
            else:
                train_dataset = SpuCoBirdsDataset(file_list=files_path)
        val_loader = create_spuco_birds_testdataloader(normalization=normalization)
    elif args.dataset == "spuco_birds_larger":
        files_path = "./data/selection/spuco_birds/ablations/larger_trainset/train_split.txt"
        if args.synthetic_augmentation == "config":
            augmented_files_path = "./data/selection/spuco_birds/ablations/larger_trainset/config_files.txt"
            train_dataset = SpuCoBirdsAugmentedDataset(file_list=files_path, augmented_file_list=augmented_files_path, alpha=args.alpha)
        else:
            if args.synthetic_augmentation_txt_file!="":
                # when manually parsing the txt with the augmented images
                train_dataset = SpuCoBirdsAugmentedDataset(file_list=files_path, augmented_file_list=args.synthetic_augmentation_txt_file, alpha=args.alpha)
            else:
                train_dataset = SpuCoBirdsDataset(file_list=files_path)
        val_loader = create_spuco_birds_testdataloader(normalization=normalization)
    elif args.dataset == "celeba":
        files_path = "./data/selection/celeba/selected_celeba_hq_train.txt"
        if args.synthetic_augmentation == "config":
            augmented_files_path = "./data/selection/celeba/config_files.txt"
            train_dataset = CelebAHQAugmentedDataset(file_list=files_path, augmented_file_list=augmented_files_path, alpha=args.alpha)
        else:
            if args.synthetic_augmentation_txt_file!="":
                # when manually parsing the txt with the augmented images
                train_dataset = CelebAHQAugmentedDataset(file_list=files_path, augmented_file_list=args.synthetic_augmentation_txt_file, alpha=args.alpha)
            else:
                train_dataset = CelebAHQDataset(file_list=files_path)
        val_loader = create_celeba_hq_testdataloader(normalization=normalization)
    elif args.dataset == "pets":
        files_path="./data/selection/pets/train_5shot.txt"
        if args.synthetic_augmentation == "config":
            augmented_files_path = "./data/selection/pets/config_files.txt"
            train_dataset = PetsAugmentedDataset(file_list=files_path, augmented_file_list=augmented_files_path, alpha=args.alpha)
        else:
            if args.synthetic_augmentation_txt_file!="":
                # when manually parsing the txt with the augmented images
                train_dataset = PetsAugmentedDataset(file_list=files_path, augmented_file_list=args.synthetic_augmentation_txt_file, alpha=args.alpha)
            else:
                train_dataset = PetsDataset(file_list=files_path)
        val_loader = create_pets_testdataloader(normalization=normalization)
    else:
        # NotImplementedError for not implemented datasets
        NotImplementedError

    # load train loader with specified augmentations
    if args.augmentation == "a1":
        print("Using A1 augmentations")
        train_loader = create_a1_loader(train_dataset, device, num_classes=n_classes, batchsize=batchsize, normalization=normalization)
    elif args.augmentation == "basic":
        print("Using basic augmentations")
        train_loader = create_basic_loader(train_dataset, device, num_classes=n_classes, batchsize=batchsize, normalization=normalization)
    elif args.augmentation == "cutmix":
        print("Using basic+cutmix augmentations")
        train_loader = create_cutmix_loader(train_dataset, device, num_classes=n_classes, batchsize=batchsize, normalization=normalization)
    elif args.augmentation == "mixup":
        print("Using basic+mixup augmentations")
        train_loader = create_mixup_loader(train_dataset, device, num_classes=n_classes, batchsize=batchsize, normalization=normalization)
    elif args.augmentation == "aa":
        print("Using aa augmentations")
        train_loader = create_aa_loader(train_dataset, device, num_classes=n_classes, batchsize=batchsize, normalization=normalization)
    elif args.augmentation == "very_basic":
        print("Using very basic augmentations")
        train_loader = create_very_basic_loader(train_dataset, device, num_classes=n_classes, batchsize=batchsize, normalization=normalization)
    else:
        raise ValueError(f"Unknown augmentation type: {args.augmentation}") 
    

    # Load teacher and train
    print("Teacher model architecture is: ", args.teacher, "pretrained on: ", args.teacher_pretrained)
    if args.dataset == "bar":
        teacher,_,_ = open_clip.create_model_and_transforms(args.teacher, pretrained=args.teacher_pretrained, device=device)
        for param in teacher.parameters():
            param.requires_grad = False
        teacher.eval().to(device)
        tokenizer = open_clip.get_tokenizer(args.teacher)
        text_inputs = tokenizer([f"a photo of a {label}." for label in BAR_LABELS]).to(device)
        text_features = teacher.encode_text(text_inputs)
        text_features /= text_features.norm(dim=-1, keepdim=True)

        # perform training
        last_acc = bar_train(args.epochs, model, teacher, text_features, train_loader, val_loader, criterion, optimizer, device, validation_interval=args.validation_interval, metrics_log_path=metrics_log_path)
        print("Training complete. Last validation accuracy:", last_acc)
    elif args.dataset == "spuco_birds" or args.dataset == "spuco_birds_larger":
        # Load agregated model as teacher
        teacher = SpuCoBirdsCLIPTeacher(model_name=args.teacher, pretrained=args.teacher_pretrained)

        # perform training
        last_acc = spuco_train(args.epochs, model, teacher, train_loader, val_loader, criterion, optimizer, device, validation_interval=args.validation_interval, metrics_log_path=metrics_log_path)
        print("Training complete. Last validation accuracy:", last_acc)
    elif args.dataset == "celeba":
        teacher,_,_ = open_clip.create_model_and_transforms(args.teacher, pretrained=args.teacher_pretrained, device=device)
        for param in teacher.parameters():
            param.requires_grad = False
        teacher.eval().to(device)
        tokenizer = open_clip.get_tokenizer(args.teacher)
        text_inputs = tokenizer([f"a photo of a {label}." for label in CELEBA_LABELS]).to(device)
        text_features = teacher.encode_text(text_inputs)
        text_features /= text_features.norm(dim=-1, keepdim=True)

        # perform training
        last_acc = celeba_train(args.epochs, model, teacher, text_features, train_loader, val_loader, criterion, optimizer, device, validation_interval=args.validation_interval, metrics_log_path=metrics_log_path)
        print("Training complete. Last validation accuracy:", last_acc)
    elif args.dataset == "pets":
        teacher,_,_ = open_clip.create_model_and_transforms(args.teacher, pretrained=args.teacher_pretrained, device=device)
        for param in teacher.parameters():
            param.requires_grad = False
        teacher.eval().to(device)
        tokenizer = open_clip.get_tokenizer(args.teacher)
        text_inputs = tokenizer([f"a photo of a {label}." for label in PETS_LABELS]).to(device)
        text_features = teacher.encode_text(text_inputs)
        text_features /= text_features.norm(dim=-1, keepdim=True)

        # perform training
        last_acc = pets_train(args.epochs, model, teacher, text_features, train_loader, val_loader, criterion, optimizer, device, validation_interval=args.validation_interval, metrics_log_path=metrics_log_path)
        print("Training complete. Last validation accuracy:", last_acc)
    else:
        # NotImplementedError for not implemented datasets
        NotImplementedError

    # Save final model checkpoint
    final_ckpt_path = os.path.join(local_output_dir, "model_final.pth")
    torch.save({
        "epoch": args.epochs,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "args": vars(args),
    }, final_ckpt_path)
    print(f"Saved final checkpoint to: {final_ckpt_path}")

