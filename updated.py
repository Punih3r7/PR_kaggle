#part1
import os
print(os.listdir("/kaggle/input"))


#part2
import os
print(os.listdir("/kaggle/input/competitions"))

#part3
# Step 0 — Imports
import os
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Step 1 — Paths (correct for Kaggle competition)
base_path = "/kaggle/input/competitions/fall-2025-pu-prl-lab-performance-1"
print("Files in base path:", os.listdir(base_path))

image_dir = os.path.join(base_path, "mnist-bengali", "samples")
train_csv = os.path.join(base_path, "train.csv")
sample_submission_csv = os.path.join(base_path, "sample_submission.csv")

# Step 2 — Load train CSV
train_df = pd.read_csv(train_csv)
train_df["path"] = train_df["filename"].apply(lambda x: os.path.join(image_dir, x))
train_df.head()

# Step 3 — Train/Validation Split
train_data, val_data = train_test_split(
    train_df, test_size=0.2, stratify=train_df["digit"], random_state=42
)

# Step 4 — Transform (with augmentation for training)
train_transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28, 28)),
    transforms.RandomRotation(10),                          # NEW: slight rotation
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),  # NEW: slight shift
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

val_transform = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Step 5 — Dataset Class
class BengaliDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img = Image.open(self.df.iloc[idx]["path"]).convert("L")  # force grayscale
        if self.transform:
            img = self.transform(img)
        label = self.df.iloc[idx]["digit"]
        return img, label

# Step 6 — DataLoaders
batch_size = 128
train_dataset = BengaliDataset(train_data, transform=train_transform)   # augmented
val_dataset   = BengaliDataset(val_data,   transform=val_transform)     # clean

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True)
val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

# Step 7 — Deeper CNN Model
class BengaliCNN(nn.Module):
    def __init__(self):
        super(BengaliCNN, self).__init__()
        # Block 1
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.bn1   = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1)
        self.bn2   = nn.BatchNorm2d(32)
        # Block 2
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn3   = nn.BatchNorm2d(64)
        self.conv4 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn4   = nn.BatchNorm2d(64)
        # Block 3
        self.conv5 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn5   = nn.BatchNorm2d(128)

        self.pool    = nn.MaxPool2d(2, 2)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)

        self.fc1 = nn.Linear(128 * 3 * 3, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        # Block 1
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)            # 28→14
        x = self.dropout1(x)
        # Block 2
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.pool(x)            # 14→7
        x = self.dropout1(x)
        # Block 3
        x = F.relu(self.bn5(self.conv5(x)))
        x = self.pool(x)            # 7→3
        x = self.dropout1(x)

        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return x

# Step 8 — Training Setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = BengaliCNN().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)  # L2 reg
criterion = nn.CrossEntropyLoss(label_smoothing=0.1)                           # label smoothing

# NEW: LR Scheduler — reduce LR when val accuracy plateaus
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='max', factor=0.5, patience=2, verbose=True
)

# Step 9 — Training Loop
epochs = 20    # more epochs (scheduler + early stopping handles overfitting)
best_val_acc = 0.0
best_model_path = "/kaggle/working/best_model.pt"

for epoch in range(epochs):
    model.train()
    train_loss, correct = 0, 0

    for data, target in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} - Training"):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()

        train_loss += loss.item() * data.size(0)
        correct += output.argmax(dim=1).eq(target).sum().item()

    train_loss /= len(train_loader.dataset)
    train_acc   = correct / len(train_loader.dataset)

    # Validation
    model.eval()
    val_loss, correct = 0, 0
    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            val_loss += criterion(output, target).item() * data.size(0)
            correct  += output.argmax(dim=1).eq(target).sum().item()

    val_loss /= len(val_loader.dataset)
    val_acc   = correct / len(val_loader.dataset)

    scheduler.step(val_acc)    # adjust LR based on val accuracy

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), best_model_path)

    print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.4f}, "
          f"Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}  "
          f"{'  ★ best' if val_acc == best_val_acc else ''}")

print(f"\nBest Val Accuracy: {best_val_acc:.4f}")

# Step 10 — Prediction on Test Set (using BEST model weights)
model.load_state_dict(torch.load(best_model_path))   # load best checkpoint
model.eval()

test_dir = os.path.join(base_path, "mnist-bengali", "samples")
sample_submission = pd.read_csv(sample_submission_csv)

class TestDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = os.path.join(test_dir, self.df.iloc[idx]["filename"])
        img = Image.open(img_path).convert("L")
        if self.transform:
            img = self.transform(img)
        return img, self.df.iloc[idx]["filename"]

test_dataset = TestDataset(sample_submission, transform=val_transform)
test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

predictions = []
for data, filenames in tqdm(test_loader, desc="Predicting"):
    data = data.to(device)
    output = model(data)
    pred = output.argmax(dim=1).cpu().numpy()
    for f, p in zip(filenames, pred):
        predictions.append([f, p])

submission_df = pd.DataFrame(predictions, columns=["filename", "digit"])
submission_path = "/kaggle/working/submission.csv"
submission_df.to_csv(submission_path, index=False)
print(f"Submission saved to {submission_path}")
