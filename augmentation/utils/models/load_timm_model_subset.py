import torch
import timm

from .model_wrappers import NormalizationAndResizeAndSubsetWrapper

def load_timm_model_subset(model_name="beitv2_base_patch16_224.in1k_ft_in1k", auto_resize=True):
    model = timm.create_model(model_name, pretrained=True)
    cfg = model.default_cfg
    assert cfg["input_size"][1] == cfg["input_size"][2]
    if auto_resize:
        size = cfg["input_size"][1]
    else:
        size = None
    model = NormalizationAndResizeAndSubsetWrapper(model, size=size, mean=torch.tensor(cfg["mean"]),
                                          std=torch.tensor(cfg["std"]))
    model = model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model
