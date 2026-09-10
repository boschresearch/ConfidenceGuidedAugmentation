import os
import torch
import open_clip
from open_clip.zero_shot_classifier import build_zero_shot_classifier
from open_clip.zero_shot_metadata import OPENAI_IMAGENET_TEMPLATES, IMAGENET_CLASSNAMES
from open_clip.transform import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD

import pathlib
from .model_wrappers import NormalizationAndResizeWrapper, NormalizationAndCutoutWrapper

SIMPLE_IMAGENET_TEMPLATES = (
    lambda c: f'a photo of a {c}.',)

class ZeroShotCLIP(torch.nn.Module):

    def __init__(self, device, dataset, model_name='ViT-L-14', pretrained='datacomp_xl_s13b_b90k', templates='simple',
                 weights_path='./zeroshot_model'):
        super().__init__()

        self.model = open_clip.create_model(model_name=model_name, pretrained=pretrained, device=device)

        # Compute zero shot weights
        weights_path = os.path.join(weights_path, f'{dataset}_model_{model_name}_templates_{templates}.pth')
        if os.path.isfile(weights_path):
            self.weights = torch.load(weights_path).to(device)
        else:
            weights_dir = os.path.dirname(weights_path)
            pathlib.Path(weights_dir).mkdir(exist_ok=True, parents=True)
            tokenizer = open_clip.get_tokenizer(model_name)

            if templates == 'openai':
                prompt_templates = OPENAI_IMAGENET_TEMPLATES
            else:
                prompt_templates = SIMPLE_IMAGENET_TEMPLATES

            if dataset == 'imagenet':
                CLASSNAMES = IMAGENET_CLASSNAMES
            elif dataset == 'bar':
                CLASSNAMES = ["climber","diver", "fisher", "pole vaulter", "motorsports race", "thrower"]
            elif dataset == 'celeba':
                CLASSNAMES = ["female face","male face"]
            elif dataset == 'pets':
                CLASSNAMES = ["abyssinian","american bulldog","american pit bull terrier","basset hound","beagle","bengal","birman","bombay","boxer","british shorthair","chihuahua","egyptian mau","english cocker spaniel","english setter","german shorthaired","great pyrenees","havanese","japanese chin","keeshond","leonberger","maine coon","miniature pinscher","newfoundland","persian","pomeranian","pug","ragdoll","russian blue","saint bernard","samoyed","scottish terrier","shiba inu","siamese","sphynx","staffordshire bull terrier","wheaten terrier","yorkshire terrier"]
            else:
                available_datasets = ["ImageNet", "bar", "celeba", "pets"]
                print(f"Dataset '{dataset}' is not supported. Available datasets: {available_datasets}")
                raise NotImplementedError()
            weights = build_zero_shot_classifier(self.model, tokenizer, CLASSNAMES, prompt_templates,
                                                 num_classes_per_batch=64, device=device, use_tqdm=True)

            torch.save(weights, weights_path)
            self.weights = weights

    def forward(self, img, normalize=True):

        img_emb = self.model.encode_image(img)
        if normalize:
            img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)

        return 100.0 * img_emb.float() @ self.weights


def load_clip_zero_shot(device,dataset, model_name='ViT-L-14', pretrained='datacomp_xl_s13b_b90k'):
    model = ZeroShotCLIP(device,dataset,model_name,pretrained)
    model = NormalizationAndResizeWrapper(model, 224,
                                          mean=torch.FloatTensor(OPENAI_DATASET_MEAN),
                                          std=torch.FloatTensor(OPENAI_DATASET_STD))
    model.eval()

    return model


def load_clip_zero_shot_with_cutout(device, cut_power, num_cutouts, noise_sd=0, noise_schedule='constant',
                                    noise_descending_steps=None,
                                    batches=1, checkpointing=False):
    model = ZeroShotCLIP(device)
    model = NormalizationAndCutoutWrapper(model, size=224, mean=torch.FloatTensor(OPENAI_DATASET_MEAN),
                                          std=torch.FloatTensor(OPENAI_DATASET_STD), cut_power=cut_power,
                                          noise_sd=noise_sd, noise_schedule=noise_schedule,
                                          noise_descending_steps=noise_descending_steps,
                                          num_cutouts=num_cutouts, checkpointing=checkpointing, batches=batches)
    model.eval()
    return model