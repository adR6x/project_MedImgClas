from dataset import *
from model import *
from eval import *
from torchinfo import summary
import torch
import time
from torchvision.models import vit_b_16, ViT_B_16_Weights
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

# Custom dataloaders
data_folder = "/cwork/ad641/project_MedImgClas/khanfashee/nih-chest-x-ray-14-224x224-resized/versions/3/"
save_dir = "/hpc/home/ad641/675_deep_learning/project_MedImgClas/_sandbox/Anubhav/_pretrained/"
pretrained_dir = "/cwork/ad641/project_MedImgClas/_pretrained/"
file_name = "vamoma"
batch_size = 100
workers = 8
num_classes = 15

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.Grayscale(num_output_channels=3),
    transforms.RandomRotation(10),
    transforms.RandomAffine(
        degrees=0,
        translate=(0.05, 0.05),
        scale=(0.95, 1.05)
    ),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5],
                         std=[0.5, 0.5, 0.5]),
])

# Dataloaders
train_dataset = NIHchestXray_v1(data_folder, train=True, transform=transform)
test_dataset = NIHchestXray_v1(data_folder, train=False, transform=transform)

train_loader = torch.utils.data.DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=workers,
    pin_memory=True,
)

test_loader = torch.utils.data.DataLoader(
    test_dataset,
    batch_size=batch_size,
    shuffle=True,
    num_workers=workers,
    pin_memory=True,
)                                            

# Model
model = MoExManifoldViT(
    num_classes=num_classes,
    use_moex=True,
    use_manifold=True,
    alpha_moex=1.0,
    alpha_manifold=1.0,
).to(device)

ckpt_path = pretrained_dir + file_name + ".pth"

if os.path.exists(ckpt_path):
    print(f"Loading checkpoint from {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device)

    # load model weights
    model.load_state_dict(checkpoint["model_state_dict"])

# NIH is multi-label → use BCEWithLogitsLoss
criterion = AsymmetricLoss(gamma_pos=0, gamma_neg=4, clip=0.05)
optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

# ----------------------------
# Training loop
# ----------------------------
num_epochs = 50
eval_every = 144  # iterations

iter_losses = []      # loss per iteration (train)
iter_accuracies = []  # accuracy per iteration (train)

eval_iters = []          # iteration numbers where we evaluated
train_eval_losses = []   # train loss at those iterations (mean of last 500 iters)
test_eval_losses = []    # test loss at those iterations

start_time = time.time()
global_iter = 0  # count over all epochs

# init / clear evaluation log file
with open(save_dir+file_name+"_eval.txt", "w") as f:
    f.write("iter\ttrain_loss\ttest_loss\tAUROC\tAUPR\tF1\n")

for epoch in range(1, num_epochs + 1):
    model.train()
    epoch_loss = 0.0
    epoch_acc = 0.0
    epoch_iters = 0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs}", leave=False)

    for images, labels in pbar:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True).float()

        optimizer.zero_grad()

        outputs, labels_mixed = model(images, labels)  # MoEx + Manifold happen inside
        loss = criterion(outputs, labels_mixed)

        loss.backward()
        optimizer.step()

        # ---- logging per iteration ----
        with torch.no_grad():
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()
            batch_acc = (preds == labels_mixed).float().mean().item()

        iter_losses.append(loss.item())
        iter_accuracies.append(batch_acc)

        epoch_loss += loss.item()
        epoch_acc += batch_acc
        epoch_iters += 1
        global_iter += 1

        # only update tqdm / print every 50 iterations
        if global_iter % 50 == 0:
            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "acc": f"{batch_acc:.4f}",
                "iter": global_iter,
            })

        # ============================
        # Every X iterations:
        #   - checkpoint
        #   - eval on test set
        #   - log to evaluation.txt
        # ============================
        if global_iter % eval_every == 0:
            # ---- train loss over last 500 iters (or fewer early on) ----
            recent_losses = iter_losses[-eval_every:]
            train_block_loss = float(sum(recent_losses) / len(recent_losses))

            # ---- compute test loss ----
            model.eval()
            with torch.no_grad():
                try:
                    x_test, y_test = next(iter(test_loader))
                except StopIteration:
                    # in case test_loader is empty; skip eval
                    continue

                x_test = x_test.to(device, non_blocking=True)
                y_test = y_test.to(device, non_blocking=True).float()

                out_test = model(x_test)
                batch_test_loss = criterion(out_test, y_test)
                test_loss = batch_test_loss.item()

                # compute mini-batch metrics (AUROC, AUPR, F1) on this small batch
                y_true = y_test.cpu().numpy()
                y_score = out_test.cpu().numpy()
                y_pred_bin = (y_score >= 0.5).astype(int)

                try:
                    auroc = roc_auc_score(y_true, y_score, average='macro')
                except ValueError:
                    auroc = float("nan")
                try:
                    aupr = average_precision_score(y_true, y_score, average='macro')
                except ValueError:
                    aupr = float("nan")
                try:
                    f1 = f1_score(y_true, y_pred_bin, average='micro')
                except ValueError:
                    f1 = float("nan")

            eval_iters.append(global_iter)
            train_eval_losses.append(train_block_loss)
            test_eval_losses.append(test_loss)

            # ---- append to evaluation.txt ----
            with open(save_dir+file_name+"_eval.txt", "a") as f:
                f.write(
                    f"{global_iter}\t"
                    f"{train_block_loss:.6f}\t"
                    f"{test_loss:.6f}\t"
                    f"{auroc:.6f}\t"
                    f"{aupr:.6f}\t"
                    f"{f1:.6f}\n"
                )

        model.train()
    # epoch stats
    epoch_loss /= max(epoch_iters, 1)
    epoch_acc  /= max(epoch_iters, 1)
    print(f"Epoch [{epoch}/{num_epochs}] "
          f"- loss: {epoch_loss:.4f} - acc: {epoch_acc:.4f}")

total_time = time.time() - start_time
print(f"Training finished in {total_time/60:.1f} minutes")

# ----------------------------
# Save final model weights + logs
# ----------------------------
save_path = ckpt_path
torch.save({
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "iter_losses": iter_losses,
    "iter_accuracies": iter_accuracies,
    "eval_iters": eval_iters,
    "train_eval_losses": train_eval_losses,
    "test_eval_losses": test_eval_losses,
    "num_classes": num_classes,
}, save_path)
print(f"Saved fine-tuned model to: {save_path}")

# ----------------------------
# Plots: train vs test loss
# ----------------------------
iters = np.arange(1, len(iter_losses) + 1)

# train loss (per iteration) and test loss at eval points
plt.figure(figsize=(10, 5))
plt.plot(iters, iter_losses, label="Train Loss (per iteration)", linewidth=1)
plt.plot(eval_iters, test_eval_losses, "o-", label="Test Loss (per eval)", linewidth=2)
plt.title("Train and Test Loss")
plt.xlabel("Train Iteration")
plt.ylabel("Loss")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(save_dir+file_name+"_plot.png", dpi=300)
plt.close()

print("Saved combined train/test loss plot as train_test_loss_curve.png")