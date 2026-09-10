import os
import re
import argparse


# Selection files to be adjusted
SELECTION_FILES = {
	"bar": {
		"real": [
			"BAR/bar_6x100_train_files.txt",
			"BAR/test_files_with_class_indices.txt",
		],
		"synthetic": [
			"BAR/config_files.txt",
		],
	},
	"celeba": {
		"real": [
			"celeba/selected_celeba_hq_train.txt",
			"celeba/all_celeba_hq_test.txt",
		],
		"synthetic": [
			"celeba/config_files.txt",
			"celeba/config_files_1.txt",
		],
	},
	"spuco_birds": {
		"real": [
			"spuco_birds/train_split.txt",
			"spuco_birds/train_split_larger.txt",
		],
		"synthetic": [
			"spuco_birds/config_files.txt",
		],
	},
	"spuco_birds_larger": {
		"real": [
			"spuco_birds/ablations/larger_trainset/train_split.txt",
		],
		"synthetic": [
			"spuco_birds/ablations/larger_trainset/config_files.txt",
		],
	},
	"pets": {
		"real": [
			"pets/train_5shot.txt",
			"pets/test.txt",
		],
		"synthetic": [
			"pets/config_files.txt",
			"pets/config_experiments_8x.txt",
		],
	},
	"imagenet": {
		"real": [
			"imagenet/imagenet100_subset_top100_spurious.txt",
		],
		"synthetic": [
			"imagenet/config_files_vitt.txt",
			"imagenet/config_files_vits.txt",
		],
	},
}


# some test dataloader must also be adjusted
LOADER_FILES = {
	"bar": ["bar/bar_testloader.py"],
	"celeba": [],
	"spuco_birds": ["spuco_birds/spuco_birds_testloader.py"],
	"spuco_birds_larger": ["spuco_birds/spuco_birds_testloader.py"],
	"pets": ["pets/pets_testloader.py"],
	"imagenet": ["imagenet/imagenet_testloader.py"],
}


def adjust_file(file_path: str, old_root: str, new_root: str) -> int:
	"""
	Replace the old root folder by the new root folder in a selection file.
	"""

	with open(file_path, "r", encoding="utf-8") as in_f:
		lines = in_f.readlines()

	n_adjusted = 0
	adjusted_lines = []
	for line in lines:
		if line.startswith(old_root):
			line = new_root + line[len(old_root):]
			n_adjusted += 1
		adjusted_lines.append(line)

	with open(file_path, "w", encoding="utf-8") as out_f:
		out_f.writelines(adjusted_lines)

	return n_adjusted


def adjust_loader_file(file_path: str, old_root: str, new_root: str) -> int:
	"""
	Replace the old root folder by the new root folder 
	"""

	with open(file_path, "r", encoding="utf-8") as in_f:
		content = in_f.read()

	pattern = re.compile(r"([\"'])\.?" + re.escape(old_root) + r"(?=[/\"'])")
	content, n_adjusted = pattern.subn(lambda match: match.group(1) + new_root, content)

	with open(file_path, "w", encoding="utf-8") as out_f:
		out_f.write(content)

	return n_adjusted


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--new_root", required=True, help="Root folder path")
	parser.add_argument("--old_root", required=True, help="Old root folder path")
	parser.add_argument("--dataset", default="bar", help="Dataset name")
	parser.add_argument("--data_type", required=True, choices=["real", "synthetic"], help="Type of the data where the root shall be overwritten (real, synthetic)")
	args = parser.parse_args()

	# overwrite the old root with the new root
	if args.dataset not in SELECTION_FILES:
		raise NotImplementedError(f"Unknown dataset {args.dataset}, choose one of {sorted(SELECTION_FILES.keys())}")

	selection_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
	datasets_dir = os.path.join(os.path.dirname(selection_dir), "datasets")
	old_root = args.old_root.rstrip("/")
	new_root = args.new_root.rstrip("/")
	if old_root.startswith("./"):
		old_root = old_root[1:]

	for relative_path in SELECTION_FILES[args.dataset][args.data_type]:
		file_path = os.path.join(selection_dir, relative_path)
		if not os.path.isfile(file_path):
			print(f"Skipping {file_path}, file does not exist")
			continue

		n_adjusted = adjust_file(file_path, old_root, new_root)
		print(f"Adjusted {n_adjusted} lines in {file_path}")

	# the test images are always real images, the image roots of the test
	# dataloaders are adjusted with the real data
	if args.data_type == "real":
		for relative_path in LOADER_FILES[args.dataset]:
			file_path = os.path.join(datasets_dir, relative_path)
			if not os.path.isfile(file_path):
				print(f"Skipping {file_path}, file does not exist")
				continue

			n_adjusted = adjust_loader_file(file_path, old_root, new_root)
			print(f"Adjusted {n_adjusted} paths in {file_path}")
