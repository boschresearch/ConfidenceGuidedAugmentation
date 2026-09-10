import argparse

def parse_args():
    parser = argparse.ArgumentParser(description="Argument handler for normalization and dataset.")
    parser.add_argument(
        '--augmentation',
        type=str,
        choices=['a1', 'aa', 'cutmix', 'mixup', 'basic','very_basic'],
        default='very_basic',
        help='Augmentation method to apply (a1, aa, cutmix, mixup, basic).'
    )
    parser.add_argument(
        '--synthetic_augmentation',
        type=str,
        choices=['none', 'config'],
        default='none',
        help='Augmentation method to apply (none, config, dafusion).'
    )
    parser.add_argument(
        '--dataset',
        type=str,
        default="bar",
        choices=['bar', 'celeba', 'spuco_birds', 'imagenet', 'pets'],
        help='Name or path of the dataset to use.'
    )
    parser.add_argument(
        '--student_model',
        type=str,
        default="timm/vit_tiny_patch16_224.augreg_in21k",
        help='Timm modelname for the student initial checkpoint'
    )
    parser.add_argument(
        '--student_model_checkpoint',
        type=str,
        default="None",
        help='Timm modelname for the student initial checkpoint'
    )
    parser.add_argument(
        '--alpha',
        type=float,
        default=0.5,
        help='Probability of using a synthetic augmentation.'
    )
    parser.add_argument(
        '--teacher',
        type=str,
        default="ViT-L-14",
        help='Teacher model architecture (CLIP).'
    )
    parser.add_argument(
        '--teacher_pretrained',
        type=str,
        default="datacomp_xl_s13b_b90k",
        help='Pretraining data for teacher.'
    )
    parser.add_argument(
        '--lr',
        type=float,
        default=1e-5,
        help='Learning rate for training.'
    )
    parser.add_argument(
        '--weight_decay',
        type=float,
        default=0.0,
        help='Weight decay for training.'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=300,
        help='Number of epochs for training.'
    )
    parser.add_argument(
        '--validation_interval',
        type=int,
        default=10,
        help='Interval between validation in epochs.'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='../experiments',
        help='Directory to save the output files.'
    )
    parser.add_argument(
        '--synthetic_augmentation_txt_file',
        type=str,
        default="",
        help='Option to pass a txt file directly when using a custom synthetic data augmentation method.'
    )
    return parser.parse_args()