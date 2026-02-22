import torch
from torchinfo import summary
import sys
import os
import torch.nn as nn
import torchvision
from torchvision import datasets, transforms
import torch.optim as optim
import matplotlib.pyplot as plt
import pandas as pd
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from PIL import Image

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
sys.path.insert(0, project_root)

from model import *
from dataset import *
from eval import *
from util_functions import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

## hyperparameters
num_classes = 15
num_epochs = 10
batch_size = 32
num_workers = 2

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

# Check sample
images, labels = next(iter(train_loader))
print(f"Batch img shape: {images.shape}, Labels shape: {labels.shape}")

# -------------------------
# Training Loop
# -------------------------
model = ML_MC_CNN_MoEx(num_classes)
model.to(device).to(torch.float32) 
criterion = AsymmetricLoss(gamma_pos=0, gamma_neg=4).to(device) #torch.nn.BCEWithLogitsLoss().to(device)
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-3,           # you can tune 1e-3 → 5e-4 if training unstable
    weight_decay=1e-4  # lower than your current 0.005
)
scaler = torch.amp.GradScaler("cuda")

loss_history = []

for epoch in range(num_epochs):
    epoch_loss = 0.0
    model.train()
    for image, labels in train_loader:
        image, labels = image.to(device, non_blocking=True), labels.to(device, non_blocking=True)

        optimizer.zero_grad()

        with torch.amp.autocast("cuda"):
            #for MoEx
            outputs, mixed_labels = model(image, labels) 
            loss = criterion(outputs, mixed_labels)
            #for baseline and ASL
            #outputs = model(image)
            #loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(train_loader)
    loss_history.append(avg_loss)
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")

version_name = "MoEx_ASL_more_transforms" 
save_dir = os.path.join(os.getcwd(), version_name)
os.makedirs(save_dir, exist_ok=True)

torch.save(model.state_dict(), os.path.join(save_dir, 'ml_mc_cnn_weights.pth'))
pd.DataFrame({'epoch': range(1, len(loss_history)+1), 'loss': loss_history}).to_csv(os.path.join(save_dir, 'loss_history.csv'), index=False)

## evaluate model
train_auroc, train_aupr, train_f1 = evaluate_model(model, train_loader, device)
test_auroc, test_aupr, test_f1 = evaluate_model(model, test_loader, device)

with open(os.path.join(save_dir, 'evaluation.txt'), 'w') as f:
    f.write(f"TRAIN AUROC: {train_auroc:.4f}, AUPR: {train_aupr:.4f}, F1: {train_f1:.4f}\n")
    f.write(f"TEST AUROC: {test_auroc:.4f}, AUPR: {test_aupr:.4f}, F1: {test_f1:.4f}\n")