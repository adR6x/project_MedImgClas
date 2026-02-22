import os
import pandas as pd
import torch
import torchvision.transforms.functional as F
import torch.nn as nn
from torchvision import transforms
import torchvision.transforms.functional as F

def image_location(data_dir, img_id):
    image_location = data_dir+'images-224/images-224/'+img_id
    return image_location

def image_attributes(data, img_id):

    subset = data[data['imageindex'] == img_id]          # dataframe
    row = subset.iloc[0]                                 # one row (Series)

    attributes = row[['followup', 'patientid', 'patientage', 'patientgender']].copy()
    attributes['patientgender'] = (attributes['patientgender'] == 'M')

    return torch.tensor(attributes.astype(float).tolist(), dtype=torch.float32)

train_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.05, contrast=0.05),
    transforms.RandomAffine(degrees=0, translate=(0.02, 0.02)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])
val_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])
])

transform = transforms.Compose([
    transforms.Resize((64, 64)),         # standardize size
    transforms.RandomRotation(degrees=10),  # small rotations ±10°
    transforms.RandomAffine(
        degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)
    ),                                   # slight translation/zoom
    transforms.ColorJitter(
        brightness=0.1, contrast=0.1
    ),                                   # mild intensity jitter
    #transforms.RandomHorizontalFlip(p=0.5), # optional; only if laterality not critical
    transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)), # mild blur to simulate acquisition noise
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5])  # normalize to (-1, 1) range
])