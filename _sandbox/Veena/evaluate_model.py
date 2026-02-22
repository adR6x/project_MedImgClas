import torch
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

def evaluate_model(model, loader, device):
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            y_true.append(labels.cpu().numpy())
            y_pred.append(outputs.cpu().numpy())

    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)
    y_pred_bin = (y_pred >= 0.5).astype(int)

    auroc = roc_auc_score(y_true, y_pred, average='macro')
    aupr  = average_precision_score(y_true, y_pred, average='macro')
    f1    = f1_score(y_true, y_pred_bin, average='micro')

    return auroc, aupr, f1