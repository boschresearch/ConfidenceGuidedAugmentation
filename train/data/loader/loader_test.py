

from timm.data import create_loader

def create_test_loader(test_dataset, device):

    data_config = {
        'input_size': (3, 224, 224),
        'interpolation': 'bilinear',
        'mean': (0.485, 0.456, 0.406),
        'std': (0.229, 0.224, 0.225),
        'crop_pct': 0.875,
    }

    loader_eval = create_loader(
            test_dataset,
            input_size=data_config['input_size'],
            batch_size=128,
            is_training=False,
            interpolation=data_config['interpolation'],
            mean=data_config['mean'],
            std=data_config['std'],
            num_workers=4,
            crop_pct=data_config['crop_pct'],
        )

    return loader_eval