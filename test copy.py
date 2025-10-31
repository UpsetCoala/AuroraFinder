from PIL import Image, ImageFile
from path import Path
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
import torch.optim as optim
from torch import save
from torchvision import transforms
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import binary_erosion, binary_dilation, distance_transform_edt, label
from skimage.morphology import dilation, disk
import datetime
import segmentation_models_pytorch as smp
import tqdm


ImageFile.LOAD_TRUNCATED_IMAGES = True
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


SKYFINDER_DATASET_PATH = Path("C:\\AuroraProject\\SkyFinder")
SKYFINDER_MASK_PATH = SKYFINDER_DATASET_PATH / "skyfinder_masks"
UNPACKED_CAMERA_IDS = [204, 858, 861, 1093, 3297, 3395,
                       3837, 3888, 4181, 4232, 4584, 4679,
                       4795, 4801, 5020, 5021, 6798, 7211,
                       8438, 8733, 9112, 9730, 10066, 10870,
                       11331, 17218, 19106, 19834, 21444]
REDUCED_CAMERA_IDS =[858, 861, 3395,
                       3837, 3888, 4181,
                       8438, 8733, 9112,
                       11331, 17218, 19834, 21444]


class SkyFinderDataset(Dataset):
    def __init__(self, root_dir, camera_ids, transform=None):
        self.root_dir = root_dir
        self.camera_ids = camera_ids
        self.transform = transform
        self.mask_cache = {}

        self.image_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        self.mask_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])

        self.image_mask_pairs = []
        for cam_id in self.camera_ids:
            cam_dir = os.path.join(root_dir, "for_cleaning", str(cam_id))  # Nested structure
            mask_path = os.path.join(root_dir, "skyfinder_masks", f"{cam_id}.png")

            if not os.path.exists(cam_dir):
                print(f"Warning: Camera directory {cam_dir} not found - skipping")
                continue

            if not os.path.exists(mask_path):
                print(f"Warning: Mask {mask_path} not found - skipping camera {cam_id}")
                continue

            for img_name in os.listdir(cam_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(cam_dir, img_name)
                    try:
                        with Image.open(img_path) as img:
                            img.verify() 
                        self.image_mask_pairs.append((img_path, mask_path))
                    except (IOError, OSError, Image.DecompressionBombError) as e:
                        print(f"Warning: Corrupted image {img_path} - skipping. Error: {str(e)}")
                        continue

        if not self.image_mask_pairs:
            raise ValueError("No valid image-mask pairs found. Please check your dataset structure.")

    def __len__(self):
        return len(self.image_mask_pairs)

    def __getitem__(self, idx):
        img_path, mask_path = self.image_mask_pairs[idx]

        try:
            img = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_path}: {str(e)}")
            img = Image.new('RGB', (256, 256))
            mask = Image.new('L', (256, 256))
            return self.image_transform(img), self.mask_transform(mask).squeeze(0)

        if mask_path not in self.mask_cache:
            try:
                mask = Image.open(mask_path).convert('L')
                self.mask_cache[mask_path] = self.mask_transform(mask)
            except Exception as e:
                print(f"Error loading mask {mask_path}: {str(e)}")
                mask = Image.new('L', (256, 256))
                self.mask_cache[mask_path] = self.mask_transform(mask)

        mask_tensor = self.mask_cache[mask_path]
        mask_tensor = (mask_tensor > 0.5).float()

        return self.image_transform(img), mask_tensor.squeeze(0)


def camera_path(camera_ID):
    return SKYFINDER_DATASET_PATH + f"\\{camera_ID}"

def mask_path(mask_ID):
    return SKYFINDER_DATASET_PATH + f"\\{mask_ID}.png"


START_PATH = SKYFINDER_DATASET_PATH / "checkpoint0.3.3.pth"
SAVE_PATH = SKYFINDER_DATASET_PATH / "checkpoint0.3.4.pth"



class UNet(nn.Module):
    def __init__(self):
        super(UNet, self).__init__()

        # Encoder
        self.enc1 = self.conv_block(3, 64)
        self.enc2 = self.conv_block(64, 128)
        self.enc3 = self.conv_block(128, 256)

        # Decoder
        self.dec1 = self.conv_block(256 + 128, 128)
        self.dec2 = self.conv_block(128 + 64, 64)

        # Final layer
        self.final = nn.Conv2d(64, 1, kernel_size=1)

    def conv_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),  # Added
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        enc1 = self.enc1(x)
        enc2 = self.enc2(nn.MaxPool2d(2)(enc1))
        enc3 = self.enc3(nn.MaxPool2d(2)(enc2))

        dec1 = self.dec1(torch.cat([
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)(enc3),
            enc2
        ], dim=1))

        dec2 = self.dec2(torch.cat([
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)(dec1),
            enc1
        ], dim=1))

        return self.final(dec2)


@torch.no_grad()
def validate(model, dataloader):
    model.eval()
    criterion = nn.BCEWithLogitsLoss()  # FIX: Instantiate criterion first
    total_loss = 0
    for images, masks in dataloader:
        outputs = model(images.to(device))
        loss = criterion(outputs, masks.to(device).unsqueeze(1))  # FIX: Use criterion instance
        total_loss += loss.item()
    return total_loss / len(dataloader)

def train_with_low_vram(model, dataloader, training_config, epochs=10):
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(),
                            lr=training_config["learning_rate"],  # FIX: Use correct key
                            weight_decay=0.01)
    
    # FIX: Initialize loss_history
    loss_history = []
    model.train()
    
    for epoch in range(epochs):  # FIX: Use epochs parameter, not training_config["epochs"]
        optimizer.zero_grad()
        epoch_loss = 0.0
        accumulated_batches = 0
        
        for i, (images, masks) in enumerate(dataloader):
            images, masks = images.to(device), masks.to(device)
            
            # Forward pass
            outputs = model(images)
            loss = criterion(outputs, masks.unsqueeze(1))
            
            # Scale loss for accumulation
            loss = loss / training_config['accumulation_steps']
            loss.backward()
            
            epoch_loss += loss.item() * training_config['accumulation_steps']
            accumulated_batches += 1

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            # FIX: Apply gradient noise BEFORE optimizer step
            if (i + 1) % training_config['accumulation_steps'] == 0:
                # Add gradient noise for regularization
                with torch.no_grad():
                    for param in model.parameters():
                        if param.grad is not None:
                            noise = torch.randn_like(param.grad) * 0.001
                            param.grad += noise
                
                optimizer.step()
                optimizer.zero_grad()
                
                print(f"Epoch {epoch+1}, Step {i}, Loss: {loss.item() * training_config['accumulation_steps']:.4f}")

        # Handle remaining gradients
        if accumulated_batches % training_config['accumulation_steps'] != 0:
            optimizer.step()
            optimizer.zero_grad()

        # Calculate average loss for the epoch
        avg_epoch_loss = epoch_loss / len(dataloader)
        loss_history.append(avg_epoch_loss)
        print(f"Epoch {epoch + 1}/{epochs}, Average Loss: {avg_epoch_loss:.4f}")

        save_training_results(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            loss_history=loss_history,
            config=training_config,
        )
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        print(f"Checkpoint saved at epoch {epoch + 1} to "+
              f"{SKYFINDER_DATASET_PATH}/saved_models/training_short_{timestamp}")
    
    return model

def save_training_results(model, optimizer, epoch, loss_history, config):
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = f"{SKYFINDER_DATASET_PATH}/saved_models/training_short_{timestamp}"
    os.makedirs(save_dir, exist_ok=True)

    model_path = os.path.join(save_dir, "model_weights.pth")
    save(model.state_dict(), model_path)

    checkpoint_path = os.path.join(save_dir, "checkpoint.pth")
    save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss_history': loss_history,
    }, checkpoint_path)

    config_path = os.path.join(save_dir, "config.json")
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=4)

    print(f"\nTraining results saved to: {save_dir}")
    print(f"Model weights: {model_path}")
    print(f"Training config: {config_path}")

def get_scaled_lr(base_lr=0.001, effective_batch_size=16):
    return base_lr * effective_batch_size / 32

from torchvision import transforms
import torchvision.transforms.functional as F
import random

class SkyAugment:
    def __init__(self, image_size=256):
        self.image_size = image_size

    def __call__(self, img):
        # Resize to target size
        img = F.resize(img, (self.image_size, self.image_size))
        
        # Geometric augments
        if random.random() > 0.5:
            img = F.hflip(img)
        if random.random() > 0.5:
            img = F.rotate(img, random.randint(-10, 10))
        
        # Brightness/contrast for day-night simulation
        img = F.adjust_brightness(img, random.uniform(0.5, 1.5))
        img = F.adjust_contrast(img, random.uniform(0.6, 1.4))
        
        # Simulate cloudy / foggy lighting
        img = F.adjust_saturation(img, random.uniform(0.5, 1.2))
        
        # Convert to tensor
        return transforms.ToTensor()(img)

def update_transform(dataloader, batch_size, new_size):
    """Update dataset transform and dataloader batch size"""
    # Update dataset transform
    dataloader.dataset.transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.Resize((new_size, new_size)),
        transforms.ToTensor()
    ])
    
    # Create new dataloader with updated batch size
    new_dataloader = DataLoader(
        dataloader.dataset,
        batch_size=batch_size,
        num_workers=6,
        prefetch_factor=4,
        pin_memory=True,
        persistent_workers=True,
        shuffle=True
    )
    
    return new_dataloader


# First, create the initial dataset and dataloader
transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

dataset = SkyFinderDataset(
    root_dir=SKYFINDER_DATASET_PATH,
    camera_ids=UNPACKED_CAMERA_IDS,   
    transform=transform
)

# INITIALIZE the first dataloader
dataloader = DataLoader(
    dataset,
    batch_size=2,
    num_workers=6,       
    prefetch_factor=4,       
    pin_memory=True,
    persistent_workers=True,
    shuffle=True
)

def update_transform(dataloader, batch_size, new_size):
    """Update dataset transform and dataloader batch size"""
    # Update dataset transform
    dataloader.dataset.transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.Resize((new_size, new_size)),
        transforms.ToTensor()
    ])
    
    # Create new dataloader with updated batch size
    new_dataloader = DataLoader(
        dataloader.dataset,
        batch_size=batch_size,
        num_workers=6,
        prefetch_factor=4,
        pin_memory=True,
        persistent_workers=True,
        shuffle=True
    )
    
    return new_dataloader

# FIXED: Complete training configurations
def get_scaled_lr(base_lr=0.001, effective_batch_size=16):
    return base_lr * effective_batch_size / 32
if __name__ == '__main__':
    training_config_stage1 = {
        'batch_size': 2,
        'accumulation_steps': 8,  
        'learning_rate': get_scaled_lr(0.001, effective_batch_size=16),
        'image_size': 256,
        'epochs': 5,
        'model_architecture': 'UNet'
    }

    training_config_stage2 = {
        'batch_size': 2,
        'accumulation_steps': 8,  
        'learning_rate': get_scaled_lr(0.001, effective_batch_size=16),
        'image_size': 192,
        'epochs': 10,
        'model_architecture': 'UNet'
    }

    training_config_stage3 = {
        'batch_size': 1,
        'accumulation_steps': 8,  
        'learning_rate': get_scaled_lr(0.001, effective_batch_size=8),
        'image_size': 256,
        'epochs': 10,
        'model_architecture': 'UNet'
    }

    # Initialize model
    model = UNet().to(device)

    print("=== Loading checkpoint and starting Stage 3 ===")
    # Load the model from your Stage 2 completion checkpoint
    checkpoint_path = "c:\\AuroraProject\\SkyFinder\\saved_models\\training_short_20251015_224115\\checkpoint.pth"  # Replace with actual path

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])


    # Progressive training pipeline
    # print("=== Stage 1: 256x256, batch_size=2 ===")
    # dataloader = update_transform(dataloader, batch_size=2, new_size=256)
    # model = train_with_low_vram(model, dataloader, training_config_stage1, epochs=5)

    # print("=== Stage 2: 192x192, batch_size=2 ===")
    # dataloader = update_transform(dataloader, batch_size=2, new_size=192)
    # model = train_with_low_vram(model, dataloader, training_config_stage2, epochs=10)

    print("=== Stage 3: 256x256, batch_size=1 ===")
    dataloader = update_transform(dataloader, batch_size=1, new_size=256)
    model = train_with_low_vram(model, dataloader, training_config_stage3, epochs=8)