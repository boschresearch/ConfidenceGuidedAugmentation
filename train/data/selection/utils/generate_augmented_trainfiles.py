import os
import argparse


def generate_config_files(root_folder_path: str, output_path: str, n_augmentations: int, n_classes: int) -> None:
	"""
	Create config_files.txt by:
	1) Copying all lines from train_files into the output file as-is.
	2) Appending lines for every file under each root_folder/<0-5>/config subfolder:
	   "<fullpath> <integer>" where <integer> is the subfolder name (0..5).
	"""

	# Ensure parent directory exists
	os.makedirs(os.path.dirname(output_path), exist_ok=True)

	with open(output_path, "w", encoding="utf-8") as out_f:
		# Append config file paths with folder index
		for i in range(n_classes):
			config_dir = os.path.join(root_folder_path, str(i), f"{n_augmentations}x_augments", "config")
			
			print("config dir: ", config_dir)
			if not os.path.isdir(config_dir):
				# Skip if missing
				continue

			try:
				for entry in sorted(os.listdir(config_dir)):
					print("Found file: ", entry)
					full_path = os.path.join(config_dir, entry)
					if os.path.isfile(full_path):
						out_f.write(f"{full_path} {i}\n")
			except FileNotFoundError:
				# Directory disappeared or no access; skip
				continue

def generate_config_turbo_files(root_folder_path: str, output_path: str, n_classes: int) -> None:
	"""
	Create config_files.txt by:
	1) Copying all lines from train_files into the output file as-is.
	2) Appending lines for every file under each root_folder/<0-5>/config subfolder:
	   "<fullpath> <integer>" where <integer> is the subfolder name (0..5).
	"""

	# Ensure parent directory exists
	os.makedirs(os.path.dirname(output_path), exist_ok=True)

	with open(output_path, "w", encoding="utf-8") as out_f:
		# Append config file paths with folder index
		for i in range(n_classes):
			config_dir = os.path.join(root_folder_path, str(i), "png")
			print("Checking directory: ", config_dir)
			if not os.path.isdir(config_dir):
				# Skip if missing
				print("path does not exist: ",config_dir)
				continue

			try:
				for entry in sorted(os.listdir(config_dir)):
					full_path = os.path.join(config_dir, entry)
					if os.path.isfile(full_path):
						out_f.write(f"{full_path},{i},{i}\n")
			except FileNotFoundError:
				# Directory disappeared or no access; skip
				continue


if __name__ == "__main__":
	parser = argparse.ArgumentParser()
	parser.add_argument("--root", required=True, help="Root folder path")
	parser.add_argument("--output_path", required=True, help="Output file path")
	parser.add_argument("--n_augmentations", type=int, default=1, help="Number of augmentations")
	parser.add_argument("--hypersd", action="store_true", help="Use HyperSD turbo method")
	parser.add_argument("--dataset", type=str, default="spuco_birds", help="Dataset name (default: spuco_birds)")
	args = parser.parse_args()

	if args.dataset == "spuco_birds":
		n_classes = 2
	elif args.dataset == "celeba":
		n_classes = 2
	elif args.dataset == "imagenet":
		n_classes = 100
	elif args.dataset == "bar":
		n_classes = 6
	elif args.dataset == "pets":
		n_classes = 37
	else:
		raise ValueError(f"Unknown dataset: {args.dataset}")

	if args.hypersd:
		generate_config_turbo_files(args.root, args.output_path, n_classes)
	else:
		generate_config_files(args.root, args.output_path, args.n_augmentations, n_classes)