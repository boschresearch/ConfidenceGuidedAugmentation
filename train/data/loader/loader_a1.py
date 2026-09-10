# arguments for the A1 data loader for CelebA-HQ dataset
# hyperparameters are hardcoded here

from timm.data import create_loader
from timm.data.mixup import FastCollateMixup

def create_a1_loader(train_dataset, device, num_classes=2, batchsize=128, normalization="ImageNet"):
    """
    Creates a data loader for training using the A1 augmentation policy for image datasets.
    Can only be used in a distributed training environment (due to the aug_repeats parameter >1)
    """
    if normalization=="ImageNet":
        data_config = {
            'input_size': (3, 224, 224),
            'interpolation': 'bilinear',
            'mean': (0.485, 0.456, 0.406),
            'std': (0.229, 0.224, 0.225),
            'crop_pct': 0.875,
        }
    else:
        # use CLIP normalization
        data_config = {
            'input_size': (3, 224, 224),
            'interpolation': 'bilinear',
            'mean': (0.48145466, 0.4578275, 0.40821073),
            'std': (0.26862954, 0.26130258, 0.27577711),
            'crop_pct': 0.875,
        }
    
    loader_args = {
        'batch_size': batchsize,
        'validation_batch_size': None,
        'no_aug': False,
        'reprob': 0,
        'remode': 'pixel',
        'recount': 1,
        'resplit': False,
        'train_crop_mode': None,
        'scale': (0.08, 1.0),
        'ratio': (3.0 / 4.0, 4.0 / 3.0),
        'hflip': 0.5,
        'vflip': 0.0,
        'color_jitter': 0.0, 
        'color_jitter_prob': None,
        'grayscale_prob': None,
        'gaussian_blur_prob': None,
        'aa': 'rand-m7-mstd0.5-inc1',
        'mixup': 0.2,
        'mixup_mode': 'batch',
        'mixup_switch_prob': 0.5,
        'num_classes': num_classes,
        'cutmix': 1.0,
        'aug_repeats': 3,
        'aug_splits': 0,
        'workers': 4,
        'distributed': True,
        'pin_mem': True,
        'prefetcher': True,
        'use_multi_epochs_loader': False,
        'worker_seeding': 'all',
        'device': device,
        'model_dtype': None,
    }
    
    mixup_args = dict(
        mixup_alpha=loader_args['mixup'], cutmix_alpha=loader_args['cutmix'],switch_prob=loader_args['mixup_switch_prob'], mode=loader_args['mixup_mode'], num_classes=loader_args['num_classes'])
    collate_fn = FastCollateMixup(**mixup_args)
    
    train_loader = create_loader(
        train_dataset,
        input_size=data_config['input_size'],
        batch_size=loader_args['batch_size'],
        is_training=True,
        use_prefetcher=loader_args['prefetcher'],
        no_aug=loader_args['no_aug'],
        re_prob=loader_args['reprob'],     # Random Erasing prob
        re_mode=loader_args['remode'],     # 'pixel'
        re_count=loader_args['recount'],   # usually 1 for A1/A2
        re_split=loader_args['resplit'],
        scale=loader_args['scale'],
        ratio=loader_args['ratio'],
        hflip=loader_args['hflip'],
        vflip=loader_args['vflip'],
        color_jitter=loader_args['color_jitter'],
        auto_augment=loader_args['aa'],    # 'rand-m7-mstd0.5-inc1' for A1
        num_aug_splits=loader_args['aug_splits'],
        interpolation=data_config['interpolation'],
        mean=data_config['mean'],
        std=data_config['std'],
        num_workers=loader_args['workers'],
        distributed=loader_args['distributed'],
        collate_fn=collate_fn,
        pin_memory=loader_args['pin_mem'],
        device=loader_args['device'],
        persistent_workers=loader_args['use_multi_epochs_loader'],
        worker_seeding=loader_args['worker_seeding'],
        num_aug_repeats=loader_args['aug_repeats'],
    )

    return train_loader