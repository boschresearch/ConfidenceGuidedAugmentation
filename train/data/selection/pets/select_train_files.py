import random
from collections import defaultdict

# Paths
input_file = "./datasets/oxford-iiit-pet/splits-all/train.txt"
output_file = "./train/data/selection/pets/train_5shot.txt"

# Number of samples per class
k = 5

# set seed
random.seed(42)

# Read and group by class
class_dict = defaultdict(list)

with open(input_file, "r") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        path, label = line.split()
        class_dict[label].append(line)

# Sample k per class
subset_lines = []

for label, items in class_dict.items():
    if len(items) < k:
        print(f"Warning: Class {label} has only {len(items)} samples, taking all.")
        sampled = items
    else:
        sampled = random.sample(items, k)
    
    subset_lines.extend(sampled)


# Write output
with open(output_file, "w") as f:
    for line in subset_lines:
        f.write(line.replace("images","./datasets/oxford-iiit-pet/images") + "\n")

print(f"Saved subset to {output_file}")