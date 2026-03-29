import os

print(os.listdir("/kaggle/input"))


import os
print(os.listdir("/kaggle/input/competitions"))

# =========================
# Bengali Digit Classifier — Kaggle Optimized (Single Cell)
# =========================

import os
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from sklearn.model_selection import train_test_split

# -------------------------
# Paths
# -------------------------
base_path = "/kaggle/input/competitions/fall-2025-pu-prl-lab-performance-1"
image_dir = os.path.join(base_path, "mnist-bengali", "samples")
train_csv = os.path.join(base_path, "train.csv")
sample_submission_csv = os.path.join(base_path, "sample_submission.csv")

# -------------------------
# Load Data
# -------------------------
train_df = pd.read_csv(train_csv)
train_df["path"] = train_df["filename"].apply(lambda x: os.path.join(image_dir, x))

train_data, val_data = train_test_split(
    train_df,
    test_size=0.2,
    stratify=train_df["digit"],
    random_state=42
)

# -------------------------
# Transforms
# -------------------------
transform_train = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28,28)),
    transforms.RandomRotation(12),
    transforms.RandomAffine(0, translate=(0.15,0.15)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

transform_val = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28,28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# -------------------------
# Dataset
# -------------------------
class BengaliDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img = Image.open(self.df.loc[idx, "path"])
        label = self.df.loc[idx, "digit"]
        if self.transform:
            img = self.transform(img)
        return img, label

# -------------------------
# DataLoaders
# -------------------------
batch_size = 256

train_loader = DataLoader(
    BengaliDataset(train_data, transform_train),
    batch_size=batch_size,
    shuffle=True,
    num_workers=2
)

val_loader = DataLoader(
    BengaliDataset(val_data, transform_val),
    batch_size=batch_size,
    shuffle=False,
    num_workers=2
)

# -------------------------
# Model
# -------------------------
class ImprovedBengaliCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25)
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25)
        )

        self.fc = nn.Sequential(
            nn.Linear(64*7*7, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

# -------------------------
# Training Setup
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = ImprovedBengaliCNN().to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

scaler = torch.cuda.amp.GradScaler()

# -------------------------
# Training Loop
# -------------------------
epochs = 25
best_val_acc = 0
patience = 5
counter = 0

for epoch in range(epochs):
    model.train()
    correct = 0

    for data, target in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()

        with torch.cuda.amp.autocast():
            output = model(data)
            loss = criterion(output, target)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        pred = output.argmax(1)
        correct += pred.eq(target).sum().item()

    scheduler.step()
    train_acc = correct / len(train_loader.dataset)

    # Validation
    model.eval()
    correct = 0
    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(1)
            correct += pred.eq(target).sum().item()

    val_acc = correct / len(val_loader.dataset)
    print(f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "/kaggle/working/best_model.pth")
        counter = 0
    else:
        counter += 1
        if counter >= patience:
            print("Early stopping!")
            break

# -------------------------
# TTA Prediction
# -------------------------
model.load_state_dict(torch.load("/kaggle/working/best_model.pth"))
model.eval()

sample_submission = pd.read_csv(sample_submission_csv)

class TestDataset(Dataset):
    def __init__(self, df):
        self.df = df

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        filename = self.df.loc[idx, "filename"]
        img = Image.open(os.path.join(image_dir, filename))
        return img, filename

test_loader = DataLoader(TestDataset(sample_submission), batch_size=1, shuffle=False)

def tta_predict(img):
    preds = []
    for _ in range(5):
        aug = transform_val(img).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(aug)
            preds.append(F.softmax(out, dim=1))
    return torch.mean(torch.stack(preds), dim=0).argmax().item()

predictions = []

for img, fname in tqdm(test_loader, desc="Predicting"):
    img = img[0]
    pred = tta_predict(img)
    predictions.append([fname[0], pred])

# -------------------------
# Submission
# -------------------------
submission_df = pd.DataFrame(predictions, columns=["filename", "digit"])
submission_df.to_csv("/kaggle/working/submission.csv", index=False)

print("✅ submission.csv created!")
