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

        # Image transforms
        self.image_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

        # Mask transforms
        self.mask_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])

        # Build image-mask pairs with error handling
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
                        # Verify image can be opened
                        with Image.open(img_path) as img:
                            img.verify()  # Verify it's an image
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

        # Load image with error handling
        try:
            img = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_path}: {str(e)}")
            # Return a blank image/mask pair if loading fails
            img = Image.new('RGB', (256, 256))
            mask = Image.new('L', (256, 256))
            return self.image_transform(img), self.mask_transform(mask).squeeze(0)

        # Load mask (with caching)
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

transform = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.Resize((256, 256)),
    transforms.ToTensor()])

dataset = SkyFinderDataset(
    root_dir=SKYFINDER_DATASET_PATH,
    camera_ids=UNPACKED_CAMERA_IDS,  # Use cameras 1 and 2
    transform=transform)

def camera_path(camera_ID):
    return SKYFINDER_DATASET_PATH + f"\\{camera_ID}"

def mask_path(mask_ID):
    return SKYFINDER_DATASET_PATH + f"\\{mask_ID}.png"


START_PATH = SKYFINDER_DATASET_PATH / "checkpoint0.3.3.pth"
SAVE_PATH = SKYFINDER_DATASET_PATH / "checkpoint0.3.4.pth"

training_config = {
        'batch_size': 8,
        'learning_rate': 0.001,
        'image_size': 256,
        'epochs': 10,
        'camera_ids': UNPACKED_CAMERA_IDS,
        'model_architecture': 'UNet',
        'transform_settings': {
            'normalize_mean': [0.485, 0.456, 0.406],
            'normalize_std': [0.229, 0.224, 0.225]
        }
    }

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
        # Encoder
        enc1 = self.enc1(x)
        enc2 = self.enc2(nn.MaxPool2d(2)(enc1))
        enc3 = self.enc3(nn.MaxPool2d(2)(enc2))

        # Decoder with skip connections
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
    total_loss = 0
    for images, masks in dataloader:
        outputs = model(images.to(device))
        # outputs = torch.clamp(outputs, 1e-7, 1 - 1e-7)
        loss = nn.BCEWithLogitsLoss(outputs, masks.to(device).unsqueeze(1))
        total_loss += loss.item()
    return total_loss / len(dataloader)




def train_model(model, dataloader, epochs=10, start_path=None):
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    start_epoch = 0
    loss_history = []

    if start_path and os.path.exists(start_path):
        print(f"Resuming from checkpoint: {start_path}")
        checkpoint = torch.load(start_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        loss_history = checkpoint['loss_history']

    model.train()

    for epoch in range(start_epoch, epochs):
        running_loss = 0.0
        for images, masks in dataloader:
            images, masks = images.to(device), masks.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            #outputs = torch.clamp(outputs, 1e-7, 1 - 1e-7)

            loss = criterion(outputs, masks.unsqueeze(1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            print(
                f"Batch loss: {loss.item():.4f}, Output range: {outputs.min().item():.2f} to {outputs.max().item():.2f}")
            running_loss += loss.item()

        avg_loss = running_loss / len(dataloader)
        loss_history.append(avg_loss)
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {running_loss / len(dataloader):.4f}")

        if epoch % 2 == 0:
            with torch.no_grad():
                sample_out = model(images[:1].to(device))
                print("Output range:", sample_out.min().item(), sample_out.max().item())
                print("Output mean:", sample_out.mean().item())

        save_training_results(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            loss_history=loss_history,
            config=training_config,
        )
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        print(f"Checkpoint saved at epoch {epoch + 1} to {SKYFINDER_DATASET_PATH}/saved_models/training_short_{timestamp}")


def save_training_results(model, optimizer, epoch, loss_history, config):
    # Create timestamped directory
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    save_dir = f"{SKYFINDER_DATASET_PATH}/saved_models/training_short_{timestamp}"
    os.makedirs(save_dir, exist_ok=True)

    # 1. Save model weights
    model_path = os.path.join(save_dir, "model_weights.pth")
    save(model.state_dict(), model_path)

    # 2. Save full checkpoint (to resume training)
    checkpoint_path = os.path.join(save_dir, "checkpoint.pth")
    save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss_history': loss_history,
    }, checkpoint_path)

    # 3. Save training configuration
    config_path = os.path.join(save_dir, "config.json")
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=4)

    # 4. Save loss history
    loss_path = os.path.join(save_dir, "loss_history.csv")
    with open(loss_path, 'w') as f:
        f.write("epoch,loss\n")
        for i, loss in enumerate(loss_history):
            f.write(f"{i},{loss}\n")

    # 6. Save training script snapshot
    script_path = os.path.join(save_dir, "training_script_backup.py")
    with open(__file__, 'r') as original, open(script_path, 'w') as backup:
        backup.write(original.read())

    print(f"\nTraining results saved to: {save_dir}")
    print(f"Model weights: {model_path}")
    print(f"Training config: {config_path}")


def load_model_from_checkpoint(model_class, checkpoint_path, device='cpu'):
    model = model_class()
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    return model

def preprocess_image(image_path, device='cpu'):
    image = Image.open(image_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((320, 480)),
        transforms.ToTensor(),
    ])
    image_tensor = transform(image).unsqueeze(0).to(device)
    return image_tensor, image


def predict_mask(image_path, model, device='cpu'):
    try:
        image_tensor, original_image = preprocess_image(image_path, device)

        with torch.no_grad(), torch.autocast(device_type=device):
            output = model(image_tensor)
            probs = torch.sigmoid(output)
            mask = (probs > 0.5).float().squeeze().cpu().numpy()
        return mask

    except Exception as e:
        print(f"Prediction failed for {image_path}: {str(e)}")
        return np.zeros((320, 480), dtype=np.float32)  # Return blank mask

# mask = predict_mask(image_path, model, "cpu")


THRESHOLD = 100


def create_circle_array(n):
    if n <= 0:
        raise ValueError("n must be a positive integer")

    x = np.linspace(-1, 1, n)
    y = np.linspace(-1, 1, n)
    xx, yy = np.meshgrid(x, y)
    distance = np.sqrt(xx ** 2 + yy ** 2)
    radius = 0.9
    circle = (distance <= radius).astype(int)

    return circle


def shrink_mask(mask, decrease_radius=3, minimum_square=100):
    if mask.sum() < minimum_square:
        kernel = create_circle_array(decrease_radius)
    else:
        kernel = np.ones((decrease_radius, decrease_radius))
    return binary_erosion(mask, structure=kernel)

# initial_border = mask - shrink_mask(mask)


def separate_border_arrays(border):
    labeled_borders, num_features = label(border)
    individual_borders = []
    for i in range(1, num_features + 1):
        individual_borders.append((labeled_borders == i).astype(np.uint8))
    return individual_borders


def filter_borders_by_relative_size(individual_borders, min_relative_size=0.3):
    border_sizes = [np.sum(border) for border in individual_borders]

    if not border_sizes:
        return [], []

    largest_size = max(border_sizes)
    filtered_borders = []
    discarded_borders = []

    for idx, (border, size) in enumerate(zip(individual_borders, border_sizes)):
        if size >= min_relative_size * largest_size:
            filtered_borders.append(border)
        else:
            discarded_borders.append(border)

    answer = {"filtered_borders": filtered_borders, "discarded_borders": discarded_borders}
    return answer


def filter_borders(mask, border):
    labeled, num_features = label(border)
    borders = np.array()

    if num_features > 1:
        for feature in (1, num_features):
            suspect = labeled[feature]
            for i, j in np.ndindex(np.size(suspect, 1), np.size(suspect, 1)):
                for theta in np.linspace(0, 2 * np.pi, 20):  # adjust for precision
                    k_x = int(THRESHOLD * np.cos(theta))  # Convert to integers
                    k_y = int(THRESHOLD * np.sin(theta))
                    if (i + k_x, j + k_y) in np.ndindex(np.size(suspect, 1), np.size(suspect, 1)):
                        if suspect[i + k_x, j + k_y] != 0:  # Check the array
                            np.add(borders, suspect)
    else:
        print(f"Model could not detect sky regions or flagged full sky on: {mask}")
    return border


def recompile_border(border_list):
    border_list = [np.array(border) for border in border_list if border is not None]
    if not border_list:
        return None

    first_shape = border_list[0].shape
    for border in border_list:
        if border.shape != first_shape:
            raise ValueError(f"Shape mismatch: Expected {first_shape}, got {border.shape}")

    reconstructed_border = np.zeros(first_shape, dtype=np.uint8)
    for border in border_list:
        reconstructed_border = np.logical_or(reconstructed_border, border).astype(np.uint8)

    return reconstructed_border


def clean_borderless_islands(recompiled_mask_with_leftovers):
    labeled_mask, num_features = label(recompiled_mask_with_leftovers > 0)
    has_border = np.zeros(num_features + 1, dtype=bool)
    for i in range(1, num_features + 1):
        region = (labeled_mask == i)
        has_border[i] = np.any(np.logical_and(region, recompiled_mask_with_leftovers == 1))

    cleaned_mask = recompiled_mask_with_leftovers.copy()
    for i in range(1, num_features + 1):
        if not has_border[i]:
            cleaned_mask[labeled_mask == i] = 0

    return cleaned_mask


def invert_incorrect_areas(mask, discarded_border):
    if discarded_border is None:
        return mask

    inv_mask = np.logical_not(mask).astype(np.uint8)
    shrunk_inv = shrink_mask(inv_mask)
    excesses_bordered = 2 * shrunk_inv + discarded_border
    labeled_excesses, num_features = label(excesses_bordered)

    has_border = np.zeros(num_features + 1, dtype=bool)
    for i in range(1, num_features + 1):
        region = (labeled_excesses == i)
        has_border[i] = np.any(np.logical_and(region, excesses_bordered == 1))

    excesses_to_remove = np.zeros_like(mask)
    for i in range(1, num_features + 1):
        if has_border[i]:
            excesses_to_remove[labeled_excesses == i] = 1

    corrected_mask = np.logical_and(mask, np.logical_not(excesses_to_remove))  # removing identified excesses
    return corrected_mask.astype(np.uint8)


def recompile_mask(mask, reconstructed_border):
    inner_mask = shrink_mask(mask)
    recompiled_with_leftovers = 2 * inner_mask + reconstructed_border
    recompiled_without_leftovers = clean_borderless_islands(recompiled_with_leftovers)
    return recompiled_without_leftovers

# filtered_mask = invert_incorrect_areas(mask, discarded_border)
# optimised_mask = recompile_mask(filtered_mask, filtered_border)


def reduce_false_negatives(cleaned_mask,
                           min_hole_ratio=0.00001, max_hole_ratio=0.3):

    labeled_objects, num_objects = label(cleaned_mask)
    if num_objects == 0:
        return cleaned_mask

    object_areas = [np.sum(labeled_objects == i) for i in range(1, num_objects + 1)]
    largest_object_area = max(object_areas)
    min_hole_size = int(largest_object_area * min_hole_ratio)
    max_hole_size = int(largest_object_area * max_hole_ratio)

    inverted = np.logical_not(cleaned_mask).astype(np.uint8)
    labeled_holes, num_holes = label(inverted)

    if num_holes == 0:
        return cleaned_mask
    fill_mask = np.zeros_like(cleaned_mask)

    for i in range(1, num_holes + 1):
        hole_mask = (labeled_holes == i)
        hole_size = np.sum(hole_mask)

        if (min_hole_size <= hole_size <= max_hole_size):
            fill_mask = np.logical_or(fill_mask, hole_mask)
    plt.imshow(fill_mask, cmap="jet")
    plt.title("Predicted Mask")
    plt.axis("off")
    enhanced_mask = cleaned_mask + fill_mask

    return enhanced_mask

# final_mask = reduce_false_negatives(optimised_mask)


def display_image(image):
    plt.imshow(image)
    plt.title("Original Image")
    plt.axis("off")


def display_mask(mask):
    plt.imshow(mask, cmap="gray")
    plt.title("Predicted Mask")
    plt.axis("off")

def display_optimization(image, generated_mask, optimised_mask,):
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 3, 1)
    display_image(image)
    plt.subplot(1, 3, 2)
    display_mask(generated_mask)
    plt.subplot(1, 3, 3)
    display_mask(optimised_mask)

    plt.tight_layout()
    plt.show()

#display_optimization(image, mask, final_mask)


def optimize_mask( mask, default_shape=(320, 480)):
    full_black = np.zeros(default_shape, dtype=np.uint8)
    full_white = np.ones(default_shape, dtype=np.uint8)

    if np.sum(mask) == 0:
        return full_black
    elif np.all(mask == 1):
        return full_white

    initial_border = mask - shrink_mask(mask)
    border_list = separate_border_arrays(initial_border)

    if len(border_list) == 0:
        print(f"Model could not detect sky regions or flagged full sky ")
        return full_black

    borders_separated = filter_borders_by_relative_size(
        border_list)

    clear_answer = [not_null for not_null in borders_separated.values() if len(not_null) != 0]#{"answer" : borders_separated[answer] for answer in answer_parameters if len(borders_separated[answer]) !=0}
    if len(clear_answer) == 1:
        if len(borders_separated["filtered_borders"]) ==0:
            return full_black
        else:
            return mask
    if len(clear_answer) == 2:
        filtered_border_list = borders_separated["filtered_borders"]
        discarded_borders = borders_separated["discarded_borders"]
        filtered_border = recompile_border(filtered_border_list)
        discarded_border = recompile_border(discarded_borders)
        filtered_mask = invert_incorrect_areas(mask, discarded_border)
        optimised_mask = recompile_mask(filtered_mask, filtered_border)
        final_mask = reduce_false_negatives(optimised_mask)
        return final_mask

    else:
        print(f"Optimizer lost border regions")
        return mask


def fix_mask_values(mask):
    """Ensure mask is strictly 0/1"""
    mask = np.array(mask).astype(np.float32)

    # Case 1: Values are 1/2 (shifted 0/1)
    if np.array_equal(np.unique(mask), [1, 2]):
        return Image.fromarray(mask - 1)

    # Case 2: Values are 0/2 (accidental scaling)
    elif np.array_equal(np.unique(mask), [0, 2]):
        return Image.fromarray(mask // 2)

    # Case 3: Mixed values (e.g., from arithmetic)
    else:
        return Image.fromarray((mask > 0.5).astype(np.uint8))


def combined_predict(image_path, model_a, model_b, threshold=0.5):
    # First use Model B to detect "no sky" cases
    with torch.no_grad():
        image = preprocess_image(image_path)
        output_b = model_b(image)
        prob_no_sky = torch.sigmoid(output_b).item()

    if prob_no_sky > threshold:
        return np.zeros_like(image)  # Return all-black mask
    else:
        # Otherwise use Model A
        return model_a.predict(image_path)


def weighted_ensemble(image_path, model_a, model_b):


    img_tensor, original_img = preprocess_image(image_path)

    with torch.no_grad():
        output_a = model_a(img_tensor)
        output_b = model_b(img_tensor)
        prob_a = torch.sigmoid(output_a).squeeze().cpu().numpy()
        prob_b = torch.sigmoid(output_b).squeeze().cpu().numpy()

    weight = 0.7 if np.mean(prob_b) < 0.1 else 0.3
    combined_prob = weight * prob_b + (1 - weight) * prob_a
    base_mask = (combined_prob > 0.5).astype(np.float32)
    return optimize_mask(base_mask)


def optimized_predict(image_path, model_a, model_b, threshold=0.5):
    # Preprocess
    img_tensor = preprocess_image(image_path)


    # Get both predictions
    with torch.no_grad():
        pred_a = model_a(img_tensor)
        pred_b = model_b(img_tensor)

    # If Model B is very confident about no-sky (e.g., >90%)
    if torch.sigmoid(pred_b).mean() > 0.9:
        return pred_b.squeeze().cpu().numpy()
    # Otherwise use Model A
    else:
        return pred_a.squeeze().cpu().numpy()