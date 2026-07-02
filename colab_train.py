"""
Google Colab Training Script for SkinScope-AI
Run this in Google Colab for GPU-accelerated training
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image
import numpy as np
from pathlib import Path
from tqdm import tqdm

# Mount Google Drive (uncomment when running in Colab)
# from google.colab import drive
# drive.mount('/content/drive')

# Configuration - Update these paths for your Colab setup
DATA_DIR = r"SkinDisease"  # Update to your Colab path
TRAIN_DIR = os.path.join(DATA_DIR, "train")
TEST_DIR = os.path.join(DATA_DIR, "test")
MODEL_SAVE_PATH = r"Skin_Cancer_Masterpiece_80_80.pth"

# Map disease folders to HAM10000 classes
DISEASE_MAPPING = {
    "Actinic_Keratosis": "akiec",
    "Sun_Sunlight_Damage": "akiec",
    "SkinCancer": "bcc",
    "Benign_tumors": "bkl",
    "Seborrh_Keratoses": "bkl",
    "Moles": "nv",
    "Eczema": "df",
    "Psoriasis": "df",
    "Vascular_Tumors": "vasc",
    "Vasculitis": "vasc",
    "Warts": "mel",
    "Rosacea": "mel",
}

HAM10000_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_TO_IDX = {cls: idx for idx, cls in enumerate(HAM10000_CLASSES)}
NUM_CLASSES = 7

# Image transforms
IMG_SIZE = 224
train_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(20),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_transforms = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

class SkinDiseaseDataset(Dataset):
    def __init__(self, root_dir, transforms=None):
        self.root_dir = root_dir
        self.transforms = transforms
        self.images = []
        self.labels = []
        
        # Load images from disease folders
        for folder_name in os.listdir(root_dir):
            folder_path = os.path.join(root_dir, folder_name)
            if not os.path.isdir(folder_path):
                continue
            
            # Map folder to class
            class_name = DISEASE_MAPPING.get(folder_name, None)
            if class_name is None:
                print(f"Warning: {folder_name} not in mapping, skipping...")
                continue
            
            class_idx = CLASS_TO_IDX[class_name]
            
            # Load images from this class
            for img_file in os.listdir(folder_path):
                if img_file.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    img_path = os.path.join(folder_path, img_file)
                    self.images.append(img_path)
                    self.labels.append(class_idx)
        
        print(f"Loaded {len(self.images)} images from {root_dir}")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        try:
            img = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            img = Image.new('RGB', (IMG_SIZE, IMG_SIZE))
        
        if self.transforms:
            img = self.transforms(img)
        
        return img, label

def create_model(num_classes):
    """Create ResNet50 with custom head"""
    model = models.resnet50(weights=None)
    
    # Replace final FC layer
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(512, 256),
        nn.ReLU(),
        nn.Dropout(0.5),
        nn.Linear(256, num_classes)
    )
    
    return model

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc="Training", leave=False)
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)
        
        pbar.set_postfix({'loss': total_loss / (total // len(labels) + 1), 'acc': correct / total})
    
    return total_loss / len(dataloader), correct / total

def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc="Evaluating", leave=False)
    with torch.no_grad():
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            total += labels.size(0)
            
            pbar.set_postfix({'loss': total_loss / (total // len(labels) + 1), 'acc': correct / total})
    
    return total_loss / len(dataloader), correct / total

def main():
    # Device - automatically uses GPU in Colab
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load datasets
    print("Loading training dataset...")
    train_dataset = SkinDiseaseDataset(TRAIN_DIR, transforms=train_transforms)
    
    print("Loading test dataset...")
    test_dataset = SkinDiseaseDataset(TEST_DIR, transforms=test_transforms)
    
    # Create dataloaders - using batch_size=32 for GPU
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2)
    
    # Model
    print(f"Creating ResNet50 model with {NUM_CLASSES} classes...")
    model = create_model(NUM_CLASSES).to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    # Training
    epochs = 20
    best_acc = 0
    
    for epoch in range(epochs):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        
        scheduler.step(test_loss)
        
        print(f"Epoch {epoch+1}/{epochs}")
        print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"  Test Loss: {test_loss:.4f}, Test Acc: {test_acc:.4f}")
        
        if test_acc > best_acc:
            best_acc = test_acc
            # Save model
            os.makedirs(os.path.dirname(MODEL_SAVE_PATH) or ".", exist_ok=True)
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"  Saved best model (Acc: {test_acc:.4f})")
    
    print(f"\nTraining complete! Best test accuracy: {best_acc:.4f}")
    print(f"Model saved to: {MODEL_SAVE_PATH}")

if __name__ == "__main__":
    main()
