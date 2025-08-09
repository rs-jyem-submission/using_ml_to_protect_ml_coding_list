from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import os
from glob import glob
from PIL import Image
import pandas as pd
import numpy as np
from torch import nn
import torch
import json

config_file = open("config.json")
config_json = json.load(config_file)
num_users = len(config_json["CLIENTS_AND_PORTS"].keys())
print("NUM_USERS:", num_users)

# =====================================================================================================
# dataset_iid() will create a dictionary to collect the indices of the
# data samples randomly for each client
# IID HAM10000 datasets will be created based on this

def dataset_iid(dataset, num_users):
    num_items = int(len(dataset)/num_users)
    dict_users, all_idxs = {}, list(range(len(dataset)))
    np.random.shuffle(all_idxs)  # Shuffle indices before distributing
    
    for i in range(num_users):
        dict_users[i] = all_idxs[i * num_items: (i + 1) * num_items]
    
    return dict_users

# ==============================================================
# Custom dataset preparation to Pytorch format
class SkinData(Dataset):
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        X = Image.open(self.df['path'][index]).resize((64, 64))
        y = torch.tensor(int(self.df['target'][index]))

        if self.transform:
            X = self.transform(X)

        return X, y

if __name__ == '__main__':
    # =============================================================================
    #                         Data loading
    # =============================================================================
    df = pd.read_csv('data/HAM10000_metadata.csv')
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # Shuffle dataset
    
    lesion_type = {
        'nv': 'Melanocytic nevi',
        'mel': 'Melanoma',
        'bkl': 'Benign keratosis-like lesions ',
        'bcc': 'Basal cell carcinoma',
        'akiec': 'Actinic keratoses',
        'vasc': 'Vascular lesions',
        'df': 'Dermatofibroma'
    }

    imageid_path = {os.path.splitext(os.path.basename(x))[0]: x
                    for x in glob(os.path.join("data", '*', '*.jpg'))}

    df['path'] = df['image_id'].map(imageid_path.get)
    df['cell_type'] = df['dx'].map(lesion_type.get)
    df['target'] = pd.Categorical(df['cell_type']).codes
    
    # =============================================================================
    # Train-test split
    train, test = train_test_split(df, test_size=0.1, random_state=42)
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    # =============================================================================
    #                         Data preprocessing
    # =============================================================================
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transforms = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.Pad(3),
        transforms.RandomRotation(30),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.RandomResizedCrop(64, scale=(0.8, 1.0)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    test_transforms = transforms.Compose([
        transforms.Pad(3),
        transforms.CenterCrop(64),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    dataset_train = SkinData(train, transform=train_transforms)
    dataset_test = SkinData(test, transform=test_transforms)
    
    torch.save(dataset_train, './prepared_data/dataset_train.pt')
    torch.save(dataset_test, './prepared_data/dataset_test.pt')

    dict_users = dataset_iid(dataset_train, num_users)

    with open('./prepared_data/dict_users.json', 'w') as convert_file:
        json.dump(dict_users, convert_file)

    dict_users_test = dataset_iid(dataset_test, num_users)

    with open('./prepared_data/dict_users_test.json', 'w') as convert_file:
        json.dump(dict_users_test, convert_file)

    print("Successfully wrote json")
