import os, sys, torch, numpy as np, pandas as pd
from torch.utils.data import DataLoader
from sklearn.model_selection import KFold
from torch.cuda.amp import autocast, GradScaler
from torchvision import transforms

from model import *
from dataset import *
from eval import *
from util_functions import *

# --------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

# -------------------------
# Hyperparameters
# -------------------------
num_classes = 15     
num_epochs  = 10
batch_size  = 32
num_workers = 1
k_folds     = 5

# -------------------------
# Dataset setup
# -------------------------
data_dir = "/cwork/ad641/project_MedImgClas/khanfashee/nih-chest-x-ray-14-224x224-resized/versions/3/"
csv_path = os.path.join(data_dir, "Data_Entry_2017.csv")

df = pd.read_csv(csv_path)
img_dir = os.path.join(data_dir, "images-224", "images-224")
existing_images = set(os.listdir(img_dir))
df = df[df["Image Index"].isin(existing_images)]
print(f"Filtered dataset: {len(df)} images available")

# -------------------------
# Models to run
# -------------------------
models_to_run = [
    #("baseline_cv",  ML_MC_CNN_fast_v2,  torch.nn.BCEWithLogitsLoss),
    #("asl_cv",       ML_MC_CNN_fast_v2,  AsymmetricLoss),
    #("moex_asl_cv",  ML_MC_CNN_MoEx,     AsymmetricLoss),
    ("manifold_asl_cv", ML_MC_CNN_fast_MM, AsymmetricLoss)
]

kf = KFold(n_splits=k_folds, shuffle=True, random_state=42)

# -------------------------
# Cross‑validation
# -------------------------
for model_name, ModelClass, LossClass in models_to_run:
    print(f"\nRunning {model_name} ...")
    fold_metrics = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(df)):
        print(f"  Fold {fold+1}/{k_folds}")

        train_df, val_df = df.iloc[train_idx], df.iloc[val_idx]

        # ⬇️ Note argument order: (df, data_dir)
        train_dataset = NIHChestXray_v2(train_df, data_dir, transform=train_transform)
        val_dataset   = NIHChestXray_v2(val_df,   data_dir, transform=val_transform)

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                                  num_workers=num_workers, pin_memory=True)
        val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                                  num_workers=num_workers, pin_memory=True)

        # --- initialize model / loss / optimizer ---
        model = ModelClass(num_classes).to(device)
        criterion = LossClass().to(device) if ModelClass is not ML_MC_CNN_MoEx else LossClass(gamma_neg=4).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
        scaler = torch.amp.GradScaler("cuda")

        # --- training loop ---
        loss_history = []
        for epoch in range(num_epochs):
            model.train()
            epoch_loss = 0.0
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()

                with torch.amp.autocast("cuda"):
                    # ----- Manifold Mixup branch -----
                    if isinstance(model, ML_MC_CNN_fast_MM):
                        outputs, mixed_labels = model(images, labels)
                        loss = criterion(outputs, mixed_labels)

                    # ----- MoEx branch -----
                    elif isinstance(model, ML_MC_CNN_MoEx):
                        outputs, mixed_labels = model(images, labels)
                        loss = criterion(outputs, mixed_labels)

                    # ----- Baseline/ASL (no Mixup) -----
                    else:
                        outputs = model(images)
                        loss = criterion(outputs, labels)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                epoch_loss += loss.item()

            scheduler.step()
            avg_epoch_loss = epoch_loss / len(train_loader)
            loss_history.append(avg_epoch_loss)
            print(f"    Epoch {epoch+1}/{num_epochs} - Loss: {avg_epoch_loss:.4f}")

        # --- validation ---
        auroc, aupr, f1, acc = evaluate_model(model, val_loader, device)
        fold_metrics.append((auroc, aupr, f1, acc))
        print(f"    Fold {fold+1} → AUROC={auroc:.4f}, AUPR={aupr:.4f}, F1={f1:.4f}, ACC={acc:.4f}")

    # Average metrics across folds
    auroc_mean = np.mean([m[0] for m in fold_metrics])
    aupr_mean  = np.mean([m[1] for m in fold_metrics])
    f1_mean    = np.mean([m[2] for m in fold_metrics])
    acc_mean   = np.mean([m[3] for m in fold_metrics])

    # Save overall results
    save_dir = os.path.join(os.getcwd(), model_name)
    os.makedirs(save_dir, exist_ok=True)
    summary_path = os.path.join(save_dir, "evaluation.txt")

    pd.DataFrame({"epoch": range(1, len(loss_history)+1),
                  "loss": loss_history}).to_csv(os.path.join(save_dir, "loss_history.csv"), index=False)

    with open(summary_path, "w") as f:
        f.write(f"{k_folds}-fold Average Validation Metrics\n")
        f.write(f"AUROC: {auroc_mean:.4f}\nAUPR: {aupr_mean:.4f}\n")
        f.write(f"F1:    {f1_mean:.4f}\nACC:   {acc_mean:.4f}\n")
    print(f"Saved averaged results for {model_name}\n")

    # --- Test evaluation ---
    test_dataset = NIHChestXray_v2(df[df["Image Index"].isin(
        open(os.path.join(data_dir, "test_list_NIH.txt")).read().splitlines())],
        data_dir, transform=val_transform)

    test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    auroc_t, aupr_t, f1_t, acc_t = evaluate_model(model, test_loader, device)
    with open(summary_path, "a") as f:
        f.write("\nFinal Test Metrics\n")
        f.write(f"AUROC: {auroc_t:.4f}\nAUPR: {aupr_t:.4f}\n")
        f.write(f"F1:    {f1_t:.4f}\nACC:   {acc_t:.4f}\n")

    print(f"Appended test metrics to {summary_path}")