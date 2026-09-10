from .load_timm_model import load_timm_model_with_cutout, load_timm_model
from .load_timm_model_from_checkpoint import load_timm_model_from_checkpoint
from .load_clip_zero_shot import load_clip_zero_shot
from .load_aggregated_clip_zero_shot import load_clip_aggregated
from .load_timm_model_subset import load_timm_model_subset

def load_classifier(device, classifier_name="clip", timm_model_name=None, checkpoint_path=None,num_classes=1000,dataset="BAR",teacher_model='ViT-L-14', teacher_model_pretrained='datacomp_xl_s13b_b90k'):
    if classifier_name == "clip":
        classifier = load_clip_zero_shot(device,dataset=dataset,model_name=teacher_model,pretrained=teacher_model_pretrained)
    elif classifier_name == "aggregated_clip":
        classifier = load_clip_aggregated(device,dataset=dataset,model_name=teacher_model,pretrained=teacher_model_pretrained)
    elif classifier_name == "timm_pretrained":
        classifier = load_timm_model_from_checkpoint(timm_model_name, checkpoint_path=checkpoint_path,num_classes=num_classes)
    elif classifier_name == "timm_subset":
        classifier = load_timm_model_subset()
    else:
        raise NotImplementedError(f"Classifier {classifier_name} not implemented.")
    classifier = classifier.to(device)
    return classifier
