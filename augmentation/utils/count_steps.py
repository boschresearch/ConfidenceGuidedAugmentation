import os
from tqdm import tqdm

basepath = "./augmentations/bar/CompVis/stable-diffusion-v1-4"
n_classes = 100 # set to maximum number of classes across datasets, will skip if class folder doesn't exist
config_subfolder = "/1x_augments/num_steps"

num_steps = []
print("basepath: ", basepath)
for class_id in tqdm(range(n_classes)):
    class_folder = os.path.join(basepath, str(class_id))
    step_folder = os.path.join(class_folder, config_subfolder)
    print("step_folder: ", step_folder)
    # For matching, assume same filenames for original and augmented
    if not os.path.exists(step_folder):
        print(f"Step folder does not exist: {step_folder}")
        continue
    for txt_file in os.listdir(step_folder):
        if txt_file.endswith(".txt"):
            txt_path = os.path.join(step_folder, txt_file)
            with open(txt_path, "r") as f:
                value = int(f.read().strip())
                num_steps.append(value)
    print("Average steps so far: ", sum(num_steps) / len(num_steps) if len(num_steps) > 0 else "N/A")

# print average number of steps
if len(num_steps) > 0:
    avg_steps = sum(num_steps) / len(num_steps)
    print(f"Number of files counted: {len(num_steps)}")
    print(f"Average number of steps: {avg_steps:.2f}")
else:
    print("No step values found.")
