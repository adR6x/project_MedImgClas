from dataset import *
from model import *
from torchinfo import summary
import torch
import time

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

batch_size = 8
num_workers = 8

# -------------------------
# Dataset creation section
# -------------------------
data_dir = "/cwork/ad641/project_MedImgClas/khanfashee/nih-chest-x-ray-14-224x224-resized/versions/3/"

# Load metadata CSV
csv_path = os.path.join(data_dir, "Data_Entry_2017.csv")
df = pd.read_csv(csv_path)

# Keep only rows for which the resized image actually exists
img_dir = os.path.join(data_dir, "images-224", "images-224")
existing_images = set(os.listdir(img_dir))
df = df[df["Image Index"].isin(existing_images)]
print(f"Filtered dataset: {len(df)} images available (out of ~112k original)")

# Split into train/test (e.g., 90%/10%)
train_df, test_df = train_test_split(df, test_size=0.1, random_state=42, shuffle=True)
print(f"Train: {len(train_df)} | Test: {len(test_df)}")

# -------------------------
# Datasets and loaders
# -------------------------
train_dataset = NIHChestXray_v2(train_df, data_dir=data_dir, transform=transform)
test_dataset  = NIHChestXray_v2(test_df,  data_dir=data_dir, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

start = time.time()
count = 1

for image, label in train_loader:
    count += 1
    print(count)

    if count == 50:
        break

end = time.time()

print(f"Time for 50 iterations: {end - start:.4f} seconds")