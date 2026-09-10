import os            

def generate_config_files(train_files_path: str, root_folder_path: str, output_path: str) -> None:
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
		for i in range(2):
			config_dir = os.path.join(root_folder_path, str(i), "/1x_augments", "config")
			
			if not os.path.isdir(config_dir):
				# Skip if missing
				continue

			try:
				for entry in sorted(os.listdir(config_dir)):
					full_path = os.path.join(config_dir, entry)
					if os.path.isfile(full_path):
						#if "0_config" in full_path or "1_config" in full_path:
						#if "0_config" in full_path:
						out_f.write(f"{full_path},{i},{i}\n")
			except FileNotFoundError:
				# Directory disappeared or no access; skip
				continue

def generate_config_turbo_files(train_files_path: str, root_folder_path: str, output_path: str) -> None:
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
		for i in range(2):
			config_dir = os.path.join(root_folder_path, str(i), "png")
			print("Checking directory: ", config_dir)
			if not os.path.isdir(config_dir):
				# Skip if missing
				print("Directory does not exist")
				continue

			try:
				for entry in sorted(os.listdir(config_dir)):
					full_path = os.path.join(config_dir, entry)
					if os.path.isfile(full_path):
						out_f.write(f"{full_path},{i},{i}\n")
			except FileNotFoundError:
				# Directory disappeared or no access; skip
				continue
