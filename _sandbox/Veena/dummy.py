import os

data_dir = "/cwork/ad641/project_MedImgClas/khanfashee/nih-chest-x-ray-14-224x224-resized/versions/3/"
img_folder = os.path.join(data_dir, "images-224", "images-224")  # adjust to match your path

missing = 0
with open(os.path.join(data_dir, "train_val_list_NIH.txt")) as f:
    for name in f:
        fname = name.strip()
        if not os.path.exists(os.path.join(img_folder, fname)):
            missing += 1
            if missing < 5:
                print("Missing:", fname)
print(f"Total missing files: {missing}")