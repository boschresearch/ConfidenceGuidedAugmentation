import torch
import timm

from .model_wrappers import NormalizationAndCutoutWrapper, NormalizationAndResizeWrapper, \
    NormalizationAndRandomNoiseWrapper
from collections import OrderedDict

def load_timm_model_from_checkpoint(model_name, checkpoint_path,num_classes=6, auto_resize=True):
    model = timm.create_model(model_name, pretrained=True, num_classes=num_classes)

    if "imagenet" in checkpoint_path:
        # imagenet checkpoints originate from distributed training, which requires differen loading
        state_dict = torch.load(checkpoint_path)["model_state_dict"]
        # Remove 'module.' prefix if present
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith("module."):
                new_state_dict[k[7:]] = v
            else:
                new_state_dict[k] = v
        model.load_state_dict(new_state_dict)
    else:
        ckpt = torch.load(checkpoint_path, map_location='cuda:0')
        model.load_state_dict(ckpt["model_state_dict"], strict=True)

    cfg = model.default_cfg
    assert cfg["input_size"][1] == cfg["input_size"][2]
    if auto_resize:
        size = cfg["input_size"][1]
    else:
        size = None
    # model = NormalizationAndResizeWrapper(model, size=size, mean=torch.tensor(cfg["mean"]),
    #                                       std=torch.tensor(cfg["std"]))

    # fine-tuned models use CLIP mean
    clip_mean = [0.48145466, 0.4578275, 0.40821073]
    clip_std = [0.26862954, 0.26130258, 0.27577711]

    model = NormalizationAndResizeWrapper(model, size=size, mean=torch.tensor(clip_mean),std=torch.tensor(clip_std))

    model = model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model
