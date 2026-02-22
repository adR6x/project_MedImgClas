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
from sklearn.model_selection import KFold
import numpy as np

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

models_to_run = [
    ("baseline_cv", ML_MC_CNN_fast_v2, torch.nn.BCEWithLogitsLoss),
    ("asl_cv", ML_MC_CNN_fast_v2, AsymmetricLoss),
    ("moex_asl_cv", ML_MC_CNN_MoEx, AsymmetricLoss)
]

k_folds = 5
kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)

for model_name, ModelClass, LossClass in models_to_run:
    print(f"\nRunning {model_name} ...")
    fold_metrics = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(df)):
        print(f"  Fold {fold+1}/{k_folds}")
        train_df = df.iloc[train_idx]
        val_df   = df.iloc[val_idx]

        # ---- datasets / loaders as before ----
        train_dataset = NIHChestXray_v2(train_df, data_dir, transform=transform)
        val_dataset   = NIHChestXray_v2(val_df,   data_dir, transform=transform)
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=4, pin_memory=True)
        val_loader   = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

        # ---- model, loss, optimizer ----
        model = ModelClass(num_classes).to(device)
        criterion = LossClass().to(device) if ModelClass is not ML_MC_CNN_MoEx else LossClass(gamma_neg=4).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
        scaler = torch.amp.GradScaler("cuda")

        # === existing training loop ===
        loss_history = []
        for epoch in range(num_epochs):
            epoch_loss = 0.0
            model.train()
            for image, labels in train_loader:
                image, labels = image.to(device), labels.to(device)
                optimizer.zero_grad()

                # 🔹 Switch inside the loop depending on model type
                with torch.amp.autocast("cuda"):
                    if isinstance(model, ML_MC_CNN_MoEx):
                        outputs, mixed_labels = model(image, labels)
                        loss = criterion(outputs, mixed_labels)
                    else:
                        outputs = model(image)
                        loss = criterion(outputs, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                epoch_loss += loss.item()

            scheduler.step()
            loss_history.append(epoch_loss / len(train_loader))

        # === evaluate after training ===
        auroc, aupr, f1 = evaluate_model(model, val_loader, device)
        fold_metrics.append((auroc, aupr, f1))
        print(f"    Fold {fold+1} done, AUROC={auroc:.4f}, AUPR={aupr:.4f}, F1={f1:.4f}")

    auroc_mean = np.mean([m[0] for m in fold_metrics])
    aupr_mean  = np.mean([m[1] for m in fold_metrics])
    f1_mean    = np.mean([m[2] for m in fold_metrics])

    # --- save one summary ---
    save_dir = os.path.join('_sandbox/Anubhav/_pretrained', model_name)
    os.makedirs(save_dir, exist_ok=True)

    torch.save(model.state_dict(), os.path.join(save_dir, "final_weights.pth"))
    pd.DataFrame({'epoch': range(1, len(loss_history)+1), 'loss': loss_history}).to_csv(os.path.join(save_dir, "loss_history.csv"), index=False)
    with open(os.path.join(save_dir, "evaluation.txt"), "w") as f:
        f.write(f"{k_folds}-fold average metrics\nAUROC: {auroc_mean:.4f}, AUPR: {aupr_mean:.4f}, F1: {f1_mean:.4f}\n")
    print(f"Saved averaged results for {model_name}\n")