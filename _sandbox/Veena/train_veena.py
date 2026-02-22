import torch
from torchinfo import summary
import sys
import os
import torch.nn as nn
import torchvision
from torchvision import datasets, transforms
import torch.optim as optim
import matplotlib.pyplot as plt

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../'))
sys.path.insert(0, project_root)

from _sandbox.Veena.model_veena import ML_MC_CNN_fast
from dataset import NIHchestXray
from _sandbox.Veena.evaluate_model import evaluate_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

#hyper parameters
num_classes = 15
learning_rate = 0.001
num_epochs = 10

model = ML_MC_CNN_fast(num_classes)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate, weight_decay = 0.005, momentum = 0.9)  

# Custom dataloaders
data_folder = "/cwork/ad641/project_MedImgClas/khanfashee/nih-chest-x-ray-14-224x224-resized/versions/3/"
workers = 2
model.to(device)

## Dataloaders
transform = transforms.Compose([transforms.Resize((64, 64)), transforms.ToTensor()])
train_dataset = NIHchestXray(data_folder, train=True, attributes=False, transform=transform)
#test_dataset = NIHchestXray(data_folder, train=False, attributes=False)

#train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=workers, pin_memory=True)

subset_indices = torch.randperm(len(train_dataset))[:1000]
train_subset   = torch.utils.data.Subset(train_dataset, subset_indices)
train_loader   = torch.utils.data.DataLoader(train_subset, batch_size=32, shuffle=True)

## training loop
loss_history = []

for epoch in range(num_epochs):        # num_epochs, not num_classes
    epoch_loss = 0.0
    model.train()

    for i, (image, labels) in enumerate(train_loader):
        image, labels = image.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(image)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(train_loader)
    loss_history.append(avg_loss)
    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")

## plot and save loss curve
plt.figure(figsize=(6,4))
plt.plot(range(1, num_epochs+1), loss_history, marker='o')
plt.title('Training Loss Curve')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.grid(True)
plt.tight_layout()
plt.savefig('training_loss_curve.png', dpi=300)
plt.close()

torch.save(model.state_dict(), 'ml_mc_cnn_weights.pth')

## evaluate model
train_auroc, train_aupr, train_f1 = evaluate_model(model, train_loader, device)
test_auroc, test_aupr, test_f1    = evaluate_model(model, test_loader, device)

