import torch
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score
import os
import pandas as pd
import torchvision.transforms.functional as F
import torch.nn as nn
import torch.nn.functional as F

def evaluate_model(model, loader, device):
    model.eval()
    y_true, y_pred = [], []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            # handle tuple output (e.g., MoEx model)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            y_true.append(labels.cpu().numpy())
            y_pred.append(outputs.cpu().numpy())

    y_true = np.concatenate(y_true)
    y_pred = np.concatenate(y_pred)

    # binary outputs using threshold 0.5
    y_pred_bin = (y_pred >= 0.5).astype(int)

    # --- Metrics ---
    auroc = roc_auc_score(y_true, y_pred, average='macro')
    aupr  = average_precision_score(y_true, y_pred, average='macro')
    f1    = f1_score(y_true, y_pred_bin, average='micro')

    # sample-wise accuracy (average per-label correctness)
    accuracy = (y_pred_bin == y_true).mean()

    # if you prefer strict exact-match accuracy, use instead:
    # accuracy = accuracy_score(y_true, y_pred_bin)

    return auroc, aupr, f1, accuracy