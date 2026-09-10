# ConfiG: Improving Knowledge Distillation Under Unknown Covariate Shift Through Confidence-Guided Data Augmentation

## Abstract and Overview

<p align="center">
  <img src="assets/teaser.png" alt="ConfiG teaser" width="100%">
</p>

Large foundation models trained on extensive datasets demonstrate strong zero-shot capabilities in various domains. Knowledge distillation has become an established tool for transferring knowledge from foundation models to small student networks when data and model size are constrained. However, the efficacy of distillation is often hampered by limited training data coverage. This can result in a covariate shift between training and test data which in turn can lead the student to exploit spurious features or even shortcut learning. We address this problem by introducing a novel diffusion-based data augmentation strategy that generates images by maximizing the disagreement between the teacher and the student, effectively creating challenging samples that the student struggles with, thus mitigating the problem of covariate shift. Experiments demonstrate that, compared to state-of-the-art diffusion-based data augmentation baselines, our approach is best or second-best in sample mean accuracy and improves the worst group and mean group accuracy on CelebA-HQ, SpuCo Birds and BAR as well as the spurious score on Spurious ImageNet under covariate shift. 

- [Datasets](#datasets)
- [ConfiG](#config)
  - [Training the auxiliary student](#training-the-auxiliary-student)
  - [Nulltext Inversion](#nulltext-inversion)
  - [Guided Generation](#guided-generation)
  - [Training the Final Student Models](#training-the-final-student-models)
- [Dependencies](#dependencies)
- [Acknowledgements](#acknowledgements)


## Datasets

For direct integration with this codebase, all real datasets should be put in a subfolder `datasets`. We use custom subsets of the CelebA-HQ, SpuCo Birds, BAR and ImageNet datasets. The subsets which we use as real training images are defined through txt files (located in `train/data/selection`). Alternatively, it is possible to modify the root folders in these txt files to map to the data in your location. For selecting the subset of CelebA-HQ, we used a mapping file from CelebAMask-HQ (https://github.com/switchablenorms/CelebAMask-HQ), which is not required for training or generating augmentations.

The datasets can be downloaded here:

- CelebA-HQ: (https://github.com/tkarras/progressive_growing_of_gans)
- SpuCo Birds: (https://spuco.readthedocs.io/en/latest/user-guide/spuco_datasets.html#spucoanimals). SpuCo Birds refers to the landbird/waterbird classes of the SpuCo Animals dataset
- BAR: (https://github.com/alinlab/BAR)
- ImageNet: (https://www.image-net.org/download.php)
- OxfordPets: (https://www.robots.ox.ac.uk/~vgg/data/pets/)

By default the code expects all datasets to be in a subfolder "datasets" of the current folder. The datasets can be located at a different path by simply modifying the root folders in the files in "train/data/selection" for the respective datasets. This can also be done with the file "train/data/selection/utils/adjust_data_root.py" by calling for example

```bash
cd train/data/selection/utils
python adjust_data_root.py --dataset "bar" --data_type "real" --old_root "/datasets" --new_root "/path/to/dataset"
```

The same script is used with `--data_type "synthetic"` to adjust the root folder of the generated augmentations. For the BAR and Pets dataset, the path to the folder containing the testset is set in the test dataloaders explicitely.

## ConfiG

#### Step 1: Training the auxiliary student

The first step of ConfiG involves training an auxiliary student model. For the group-shift datasets we use the `very_basic` augmentation scheme which refers to only random resized crops. For ImageNet we use A1 augmentations which require a distributed training setup (we used 2 GPUs). The following commands launch the training of the auxiliary models. The specific group shift dataset can be chosen by setting the option `dataset` to `celeba`, `spuco_birds`, `bar` or `pets`. `imagenet` refers to the ImageNet-100 dataset. The training scripts must be launched from the `train` directory.

```bash
cd train
python group_shift_distillation.py \
    --lr 1e-5 \
    --augmentation "very_basic" \
    --synthetic_augmentation "none" \
    --dataset "spuco_birds" \
    --output_dir "./experiments/spuco_birds"
```

```bash
cd train
torchrun --nproc_per_node=2 --master_port="12312" imagenet_100_distillation.py \
    --lr 1e-5 \
    --weight_decay 0.02 \
    --augmentation "a1" \
    --synthetic_augmentation "none" \
    --dataset "imagenet" \
    --output_dir "/experiments/imagenet" \
    --validation_interval 1
```

Each run creates an experiment folder inside `--output_dir` which contains the validation metrics and the checkpoints of the student. The final checkpoint is stored as `model_final.pth`.

#### Step 2: Nulltext Inversion

Before performing the guided generation with ConfiG, null-text inversion is used to obtain an initialization for the optimization problem. We use 20 inversion steps for the group-shift datasets and 25 steps for ImageNet-100. For CelebA-HQ and SpuCo Birds set `images_per_class=250`, for BAR and ImageNet-100 set `images_per_class=100`, for Pets set `images_per_class=5`. Note that the implementation of null-text inversion is specific to Stable Diffusion 1.4. The path to the diffusion model can be adjusted via model_path. The inversion scripts must be launched from the `augmentation` directory.

```bash
cd augmentation
python inversion.py dataset="spuco_birds" images_per_class=250 num_ddim_steps=20
python inversion.py dataset="imagenet" images_per_class=100 num_ddim_steps=25
```

#### Step 3: Guided Generation

After obtaining the nulltext inversions, the confidence-guided generation can be started. The option `dataset` has to match the dataset that was inverted, `results_folder` has to point to the folder which contains the inversions and `/experiments/spuco_birds/auxiliary_experiment_id/model_final.pth` must be exchanged with the checkpoint of the auxiliary student. For all experiments we only utilize the final student which was trained for 300 epochs. For CelebA-HQ, BAR and the Pets dataset we use a zero-shot clip teacher, for SpuCo Birds the predictions are otained by aggregating over the fine-grained bird classes used to construct the dataset which is specified. The guided diffusion framework uses the implementation of [DiG-IN](https://github.com/M4xim4l/DiG-IN/tree/main). For the background-aware regularization, please download the SAM-HQ model from [here](https://drive.google.com/file/d/11yExZLOve38kRZPfRx_MRxfIAKmfMY47/view) and place it in the directory `augmentation/utils/sam`. Further details on the setup can be found in the DiG-IN repository.

```bash
cd augmentation
python guided_generation.py \
    classifier1="clip" \
    num_images_per_class=250 \
    n_augmentations=1 \
    dataset="celeba" \
    checkpoint_path="/experiments/celeba/auxiliary_experiment_id/model_final.pth" \
    results_folder="./augmentations/celeba/CompVis/stable-diffusion-v1-4"
```

```bash
cd augmentation
python guided_generation.py \
    classifier1="aggregated_clip" \
    num_images_per_class=250 \
    n_augmentations=1 \
    dataset="spuco_birds" \
    checkpoint_path="/experiments/spuco_birds/auxiliary_experiment_id/model_final.pth" \
    results_folder="./augmentations/spuco_birds/CompVis/stable-diffusion-v1-4"
```

Per default the generation of the images is carried out with fp16, but ConfiG also supports fp32

```bash
cd augmentation
python guided_generation.py \
    classifier1="timm_subset" \
    num_images_per_class=100 \
    n_augmentations=1 \
    dataset="imagenet" \
    precision="fp32" \
    checkpoint_path="/experiments/imagenet/auxiliary_experiment_id/model_final.pth" \
    results_folder="./augmentations/imagenet/CompVis/stable-diffusion-v1-4"
```

and faster inference with a Hyper-SD model

```bash
cd augmentation
python guided_generation_sdxl_turbo.py \
    classifier1="clip" \
    n_augmentations=1 \
    dataset="spuco_birds" \
    checkpoint_path="/experiments/spuco_birds/auxiliary_experiment_id/model_final.pth" \
    results_folder="/augmentations/spuco_birds/hyper-sd-xl-turbo"
```

After generating the augmentations, the file that indicates the paths for the image augmentations for the dataloader must be updated:

```bash
python train/data/selection/utils/generate_augmented_trainfiles.py \
    --output_path="./train/data/selection/spuco_birds/config_files.txt" \
    --root="./augmentation/augmentations/spuco_birds/CompVis/stable-diffusion-v1-4" \
    --n_augmentations=1 \
    --dataset="spuco_birds"
```

For augmentations that were generated with `guided_generation_sdxl_turbo.py`, the additional flag `--hypersd` has to be passed.

#### Step 4: Training the Final Student Models

The final student model can be trained like the auxiliary model with adjusting the `--synthetic_augmentation` argument. In addition the `--augmentation` argument can be used to set stronger augmentations: `basic` for stronger random resized crops, `aa` for autoaugment, `mixup` for MixUp and `cutmix` for CutMix. `very_basic` describes the standard augmentations with simple random resized crops. The augmentation `a1` is used for ImageNet-100 and can only be used in a multi-gpu setup.

```bash
cd train
python group_shift_distillation.py \
    --lr 1e-5 \
    --augmentation "mixup" \
    --synthetic_augmentation "config" \
    --dataset "spuco_birds" \
    --output_dir "./experiments/spuco_birds"
```

## Dependencies

The code was run with Python 3.10 and CUDA 12.4. The used packages are listed in `requirements.txt`:

```bash
conda create -n config python=3.10
conda activate config
pip install -r requirements.txt
```

## Acknowledgements

- timm (https://github.com/huggingface/pytorch-image-models)
- DiG-IN (https://github.com/M4xim4l/DiG-IN/tree/main)
- DASH (https://github.com/YanNeu/DASH)