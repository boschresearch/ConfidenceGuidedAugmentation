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

class AggregatedCLIP(torch.nn.Module):

    def __init__(self, device, dataset, model_name='ViT-L-14', pretrained='datacomp_xl_s13b_b90k', templates='simple',
                 weights_path='./aggregated_zeroshot_model'):
        super().__init__()

        self.model = open_clip.create_model(model_name=model_name, pretrained=pretrained, device=device)

        # Compute zero shot weights
        weights_path = os.path.join(weights_path, f'{dataset}_model_{model_name}_templates_{templates}.pth')

        if dataset == 'spuco_birds' or dataset == 'spuco_birds_larger':
            CLASSNAMES = [
                    "rooster", "hen", "ostrich", "brambling", "goldfinch", "house finch", "junco",
                    "indigo bunting", "American robin", "bulbul", "jay", "magpie", "chickadee",
                    "American dipper", "kite", "bald eagle", "vulture", "great grey owl",
                    "black grouse", "ptarmigan", "ruffed grouse", "prairie grouse", "peafowl",
                    "quail", "partridge", "african grey parrot", "macaw", "sulphur-crested cockatoo",
                    "lorikeet", "coucal", "bee eater", "hornbill", "hummingbird", "jacamar", "toucan",
                    "duck", "red-breasted merganser", "goose", "black swan", "white stork",
                    "black stork", "spoonbill", "flamingo", "little blue heron", "great egret",
                    "bittern", "crane", "limpkin", "common gallinule", "American coot", "bustard",
                    "ruddy turnstone", "dunlin", "common redshank", "dowitcher", "oystercatcher",
                    "pelican", "king penguin", "albatross"
                ]
            subgroup = [
                    "rooster", "hen", "ostrich", "brambling", "goldfinch", "house finch", "junco",
                    "indigo bunting", "American robin", "bulbul", "jay", "magpie", "chickadee",
                    "American dipper", "kite", "bald eagle", "vulture", "great grey owl",
                    "black grouse", "ptarmigan", "ruffed grouse", "prairie grouse", "peafowl",
                    "quail", "partridge", "african grey parrot", "macaw", "sulphur-crested cockatoo",
                    "lorikeet", "coucal", "bee eater", "hornbill", "hummingbird", "jacamar", "toucan"
                ]
        else:
            available_datasets = ["spuco_birds","spuco_birds_larger"]
            print(f"Dataset '{dataset}' is not supported. Available datasets: {available_datasets}")
            raise NotImplementedError()
        
        self.group_n = len(subgroup)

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


            weights = build_zero_shot_classifier(self.model, tokenizer, CLASSNAMES, prompt_templates,
                                                 num_classes_per_batch=64, device=device, use_tqdm=True)

            torch.save(weights, weights_path)
            self.weights = weights

    def forward(self, img, normalize=True):

        img_emb = self.model.encode_image(img)
        if normalize:
            img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
        
        full_sim = 100.0 * img_emb.float() @ self.weights
        # apply max pooling to waterbrid/landbird classes
        landbird_scores = full_sim[:,:self.group_n].max(dim=1).values  # (B,)
        waterbird_scores = full_sim[:,self.group_n:].max(dim=1).values  # (B,)
        return torch.stack([landbird_scores, waterbird_scores], dim=1)


def load_clip_aggregated(device,dataset, model_name='ViT-L-14', pretrained='datacomp_xl_s13b_b90k'):
    model = AggregatedCLIP(device,dataset,model_name,pretrained)
    model = NormalizationAndResizeWrapper(model, 224,
                                          mean=torch.FloatTensor(OPENAI_DATASET_MEAN),
                                          std=torch.FloatTensor(OPENAI_DATASET_STD))
    model.eval()

    return model