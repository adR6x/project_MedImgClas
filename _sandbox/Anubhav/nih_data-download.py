import os
import shutil
import kagglehub

# Download latest version of the dataset
path = kagglehub.dataset_download("khanfashee/nih-chest-x-ray-14-224x224-resized")
print("Downloaded to:", path)

# Destination directory
dest = "/cwork/ad641/project_MedImgClas/nih_chest_x/"
os.makedirs(dest, exist_ok=True)

# Copy all files/folders from downloaded dataset to the destination
for item in os.listdir(path):
    src_path = os.path.join(path, item)
    dest_path = os.path.join(dest, item)
    if os.path.isdir(src_path):
        shutil.copytree(src_path, dest_path, dirs_exist_ok=True)
    else:
        shutil.copy2(src_path, dest_path)

print(f"✅ Dataset copied to: {dest}")