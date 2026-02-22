from torch.utils.data import Dataset
from PIL import Image
import random
import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.model_selection import train_test_split

from util_functions import *

class NIHchestXray_v1(Dataset):
    def __init__(self, data_dir, train, transform=None, attributes=False):
        
        assert train in {True, False}
        assert attributes in {True, False}
        
        self.data_dir = data_dir
        self.train = train
        self.attributes = attributes
        self.transform = transform
        self.num_classes = 15

        if self.train:
            split = "train_val"
        else:
            split = "test"

        with open(self.data_dir+split+"_list_NIH.txt") as f:
            self.images = [line.strip() for line in f if line.strip()]

        data_location = self.data_dir+'data.csv'
        self.data = pd.read_csv(data_location)
        self.labels_dict = (
            self.data.groupby("imageindex")["label"]
              .apply(lambda x: torch.tensor(x.unique(), dtype=torch.long))
              .to_dict()
        )

    def __getitem__(self, idx):
        img_id = self.images[idx]
        image_location = self.data_dir+'images-224/images-224/'+img_id
        image = Image.open(image_location, mode='r').convert("L")
        
        # Labels
        label_indices = self.labels_dict[img_id]
        labels = torch.zeros(self.num_classes, dtype=torch.float32)
        labels[label_indices] = 1.0
        
        if self.transform:
            image = self.transform(image)

        if self.attributes:
            attributes = image_attributes(self.data, img_id)
            return image, labels, attributes
        elif not self.attributes:
            return image, labels
    
    def __len__(self):
        return len(self.images)


class NIHChestXray_v2(Dataset):
    def __init__(self, df, data_dir, transform=None):
        """
        Args:
            df (pd.DataFrame): dataframe containing 'Image Index' and 'Finding Labels'
            data_dir (str): root directory containing images
            transform (callable, optional): transformations to apply to images
        """
        self.df = df.reset_index(drop=True)
        self.data_dir = data_dir
        self.transform = transform

        # 15 diseases per NIH dataset
        self.classes = [
            'Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Effusion',
            'Emphysema', 'Fibrosis', 'Hernia', 'Infiltration', 'Mass', 'Nodule',
            'Pleural_Thickening', 'Pneumonia', 'Pneumothorax', 'No Finding'
        ]
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        # image name and label string
        row = self.df.iloc[idx]
        img_name = row["Image Index"]
        label_str = row["Finding Labels"]

        # full image path (account for double "images-224/images-224" nesting)
        img_path = os.path.join(self.data_dir, "images-224", "images-224", img_name)

        # open as grayscale
        image = Image.open(img_path).convert("L")

        # one-hot label vector
        labels = torch.zeros(len(self.classes), dtype=torch.float32)
        for condition in label_str.split('|'):
            condition = condition.strip()
            if condition in self.class_to_idx:
                labels[self.class_to_idx[condition]] = 1.0

        if self.transform:
            image = self.transform(image)

        return image, labels