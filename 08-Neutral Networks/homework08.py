# hw08.py
# ML Zoomcamp 2026 - Homework 8: Neural Networks and Deep Learning

import os
import json
import random
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

# ============================================================
# 1. Reproducibility
# ============================================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

device = torch.device("cpu")   # reference answers are for CPU
print(f"Using device: {device}")

# ============================================================
# 2. Download & extract data (if not already present)
# ============================================================
DATA_DIR = Path("data")
ZIP_URL = "https://github.com/SVizor42/ML_Zoomcamp/releases/download/straight-curly-data/data.zip"
ZIP_PATH = Path("data.zip")

if not DATA_DIR.exists():
    print("Downloading dataset...")
    import urllib.request
    urllib.request.urlretrieve(ZIP_URL, ZIP_PATH)
    
    print("Extracting...")
    with zipfile.ZipFile(ZIP_PATH, "r") as z:
        z.extractall(".")
    print("Done.")
else:
    print("Data directory already exists.")

# ============================================================
# 3. Model definition (exact architecture from homework)
# ============================================================
class HairModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=0)
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.hidden = nn.Linear(32 * 99 * 99, 64)
        self.output = nn.Linear(64, 1)

    def forward(self, x):
        x = self.pool(nn.functional.relu(self.conv(x)))
        x = x.flatten(start_dim=1)
        x = nn.functional.relu(self.hidden(x))
        return self.output(x)          # returns logits (no sigmoid here)

# ============================================================
# 4. Transforms
# ============================================================
evaluation_transform = transforms.Compose([
    transforms.Resize((200, 200), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

train_transform_baseline = evaluation_transform   # same for baseline

train_transform_augmented = transforms.Compose([
    transforms.Resize((200, 200), interpolation=transforms.InterpolationMode.BILINEAR),
    transforms.RandomRotation(50, interpolation=transforms.InterpolationMode.NEAREST),
    transforms.RandomResizedCrop(
        200,
        scale=(0.9, 1.0),
        ratio=(0.9, 1.1),
        interpolation=transforms.InterpolationMode.BILINEAR,
    ),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ============================================================
# 5. Datasets & DataLoaders
# ============================================================
train_dataset_baseline = datasets.ImageFolder(
    root=DATA_DIR / "train",
    transform=train_transform_baseline,
)
evaluation_dataset = datasets.ImageFolder(
    root=DATA_DIR / "test",          # held-out evaluation set
    transform=evaluation_transform,
)

loader_generator = torch.Generator().manual_seed(SEED)

train_loader = DataLoader(
    train_dataset_baseline,
    batch_size=20,
    shuffle=True,
    num_workers=0,
    generator=loader_generator,
)

evaluation_loader = DataLoader(
    evaluation_dataset,
    batch_size=20,
    shuffle=False,
    num_workers=0,
)

print(f"Train samples: {len(train_dataset_baseline)}")
print(f"Eval  samples: {len(evaluation_dataset)}")
print(f"Classes: {train_dataset_baseline.classes}")   # ['curly', 'straight']

# ============================================================
# 6. Helper: train one epoch + evaluate
# ============================================================
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.float().unsqueeze(1).to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = (torch.sigmoid(outputs) >= 0.5).float()
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return running_loss / total, correct / total

def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.float().unsqueeze(1).to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            preds = (torch.sigmoid(outputs) >= 0.5).float()
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return running_loss / total, correct / total

# ============================================================
# 7. Create model, loss, optimizer
# ============================================================
model = HairModel().to(device)
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.002, momentum=0.8)

# ---- Question 1 & 2 answers ----
print("\n" + "="*50)
print("Question 1 - Loss function:")
print("→ nn.BCEWithLogitsLoss()")
print("="*50)

total_params = sum(p.numel() for p in model.parameters())
print(f"\nQuestion 2 - Number of parameters: {total_params}")
print("="*50)

# ============================================================
# 8. Baseline training (10 epochs)
# ============================================================
print("\n=== Baseline training (10 epochs) ===")
history_baseline = {
    "train_loss": [],
    "train_accuracy": [],
    "evaluation_loss": [],
    "evaluation_accuracy": [],
}

for epoch in range(10):
    train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
    eval_loss, eval_acc = evaluate(model, evaluation_loader, criterion, device)

    history_baseline["train_loss"].append(train_loss)
    history_baseline["train_accuracy"].append(train_acc)
    history_baseline["evaluation_loss"].append(eval_loss)
    history_baseline["evaluation_accuracy"].append(eval_acc)

    print(f"Epoch {epoch+1:2d}/10 | "
          f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f} | "
          f"Eval Loss: {eval_loss:.4f}  Acc: {eval_acc:.4f}")

# Save baseline history
with open("history_baseline.json", "w") as f:
    json.dump(history_baseline, f, indent=2)
print("Saved → history_baseline.json")

# ---- Questions 3 & 4 ----
median_train_acc = float(np.median(history_baseline["train_accuracy"]))
std_train_loss = float(np.std(history_baseline["train_loss"], ddof=0))

print("\n" + "="*50)
print(f"Question 3 - Median of training accuracy: {median_train_acc:.2f}")
print(f"Question 4 - Std of training loss:       {std_train_loss:.3f}")
print("="*50)

# ============================================================
# 9. Augmented training (continue for 10 more epochs)
# ============================================================
print("\n=== Augmented training (10 more epochs) ===")

# Switch only the training transform / dataset
train_dataset_aug = datasets.ImageFolder(
    root=DATA_DIR / "train",
    transform=train_transform_augmented,
)
train_loader_aug = DataLoader(
    train_dataset_aug,
    batch_size=20,
    shuffle=True,
    num_workers=0,
    generator=torch.Generator().manual_seed(SEED),  # keep deterministic
)

history_augmented = {
    "train_loss": [],
    "train_accuracy": [],
    "evaluation_loss": [],
    "evaluation_accuracy": [],
}

for epoch in range(10):
    train_loss, train_acc = train_one_epoch(model, train_loader_aug, criterion, optimizer, device)
    eval_loss, eval_acc = evaluate(model, evaluation_loader, criterion, device)

    history_augmented["train_loss"].append(train_loss)
    history_augmented["train_accuracy"].append(train_acc)
    history_augmented["evaluation_loss"].append(eval_loss)
    history_augmented["evaluation_accuracy"].append(eval_acc)

    print(f"Epoch {epoch+1:2d}/10 | "
          f"Train Loss: {train_loss:.4f}  Acc: {train_acc:.4f} | "
          f"Eval Loss: {eval_loss:.4f}  Acc: {eval_acc:.4f}")

# Save augmented history
with open("history_augmented.json", "w") as f:
    json.dump(history_augmented, f, indent=2)
print("Saved → history_augmented.json")

# ---- Questions 5 & 6 ----
mean_eval_loss = float(np.mean(history_augmented["evaluation_loss"]))
mean_last5_acc = float(np.mean(history_augmented["evaluation_accuracy"][-5:]))

print("\n" + "="*50)
print(f"Question 5 - Mean evaluation loss (augmented):     {mean_eval_loss:.3f}")
print(f"Question 6 - Mean eval accuracy (last 5 epochs):  {mean_last5_acc:.2f}")
print("="*50)

print("\nAll done! You can now submit the numbers + the two JSON files.")

