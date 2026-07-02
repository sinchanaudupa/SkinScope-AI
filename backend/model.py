import os
import torch
import torch.nn as nn
from torchvision import models

def create_model(num_classes=7):
    # Load backbone
    model = models.resnet50(weights=None)
    num_ftrs = model.fc.in_features
    
    # SIMPLE HEAD - This matches your new 88% accuracy .pth file
    model.fc = nn.Linear(num_ftrs, num_classes)
    return model

class SkinDiseaseClassifier(nn.Module):
    def __init__(self, num_classes=7):
        super(SkinDiseaseClassifier, self).__init__()
        self.model = create_model(num_classes)
    
    def forward(self, x):
        return self.model(x)

def load_checkpoint(model, checkpoint_path, device="cpu"):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # If the checkpoint is just the state_dict
    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get('model_state_dict', checkpoint)
    else:
        state_dict = checkpoint.state_dict()

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model