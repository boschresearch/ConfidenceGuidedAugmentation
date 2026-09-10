import torch
import open_clip
from typing import Tuple, Union
from torch import nn

class SpuCoBirdsCLIPTeacher(nn.Module):
    """CLIP-based teacher model for SpuCo Birds dataset. 
    Computes max similarity scores over fine-grainer landbird and waterbird groups.
    Returns logits - for distillation the softmax of these logits to get teacher probability output vector.
    Only model_name and pretrained tag must be specified.

    # Example usage 
    teacher = SpuCoBirdsCLIPTeacher()
    # Create a dummy image of correct size for model (assumes 224). Real usage should apply teacher.transform.
    size = 224
    dummy = torch.randn(3, size, size)
    land_scores, water_scores = teacher(dummy)
    print("Landbird score:", land_scores.item())
    print("Waterbird score:", water_scores.item())
    """
    # Exact bird class name lists from SpuCo Birds dataset
    _landbirds = [
        "rooster", "hen", "ostrich", "brambling", "goldfinch", "house finch", "junco",
        "indigo bunting", "American robin", "bulbul", "jay", "magpie", "chickadee",
        "American dipper", "kite", "bald eagle", "vulture", "great grey owl",
        "black grouse", "ptarmigan", "ruffed grouse", "prairie grouse", "peafowl",
        "quail", "partridge", "african grey parrot", "macaw", "sulphur-crested cockatoo",
        "lorikeet", "coucal", "bee eater", "hornbill", "hummingbird", "jacamar", "toucan"
    ]

    _waterbirds = [
        "duck", "red-breasted merganser", "goose", "black swan", "white stork",
        "black stork", "spoonbill", "flamingo", "little blue heron", "great egret",
        "bittern", "crane", "limpkin", "common gallinule", "American coot", "bustard",
        "ruddy turnstone", "dunlin", "common redshank", "dowitcher", "oystercatcher",
        "pelican", "king penguin", "albatross"
    ]

    def __init__(self, model_name: str = "ViT-L-14", pretrained: str = "datacomp_xl_s13b_b90k", device: Union[str, torch.device, None] = None):
        super().__init__()
        self.device = torch.device(device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(model_name, pretrained=pretrained, device=self.device)
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()
        # Precompute normalized text embeddings
        self.landbird_text_features = self._encode_classes(self._landbirds)
        self.waterbird_text_features = self._encode_classes(self._waterbirds)

    def _encode_classes(self, classnames):
        prompts = [f"a photo of a {name}" for name in classnames]
        tokens = self.tokenizer(prompts).to(self.device)
        with torch.no_grad():
            text_features = self.model.encode_text(tokens)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        return text_features

    @torch.no_grad() # deactivate gradients for teacher forward pass
    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute max similarity scores for landbird and waterbird groups.
        """
        if images.dim() == 3:
            images = images.unsqueeze(0)
        images = images.to(self.device)
        img_features = self.model.encode_image(images)
        img_features = img_features / img_features.norm(dim=-1, keepdim=True)
        # use CLIP temperature scaling factor of 100.0 for logits
        landbird_logits = 100.0 * img_features @ self.landbird_text_features.T  # (B, L)
        waterbird_logits = 100.0 * img_features @ self.waterbird_text_features.T  # (B, W)
        landbird_scores = landbird_logits.max(dim=1).values  # (B,)
        waterbird_scores = waterbird_logits.max(dim=1).values  # (B,)
        return torch.stack([landbird_scores, waterbird_scores], dim=1)

    @property
    def transform(self):
        """Expose the CLIP preprocessing transform."""
        return self.preprocess