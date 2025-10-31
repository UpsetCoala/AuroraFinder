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
from tqdm import tqdm
import glob
from sklearn.metrics import jaccard_score, accuracy_score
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


def camera_path(camera_ID):
    return SKYFINDER_DATASET_PATH + f"\\{camera_ID}"

def mask_path(mask_ID):
    return SKYFINDER_DATASET_PATH + f"\\{mask_ID}.png"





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

def load_models_from_timestamps(timestamp_list, base_path="C:\\AuroraProject\\SkyFinder\\saved_models\\fin"):
    """
    Load models from a list of timestamp strings
    
    Args:
        timestamp_list: List of timestamp strings in format "YYYYMMDD_HHMMSS"
        base_path: Base path where training folders are stored
    
    Returns:
        Dictionary with timestamps as keys and loaded models as values
    """
    loaded_models = {}
    
    for timestamp in timestamp_list:
        try:
            # Construct the full checkpoint path
            folder_name = f"training_short_{timestamp}"
            checkpoint_path = os.path.join(base_path, folder_name, "checkpoint.pth")
            
            print(f"Attempting to load: {checkpoint_path}")
            
            # Check if the checkpoint file exists
            if not os.path.exists(checkpoint_path):
                print(f"❌ Checkpoint not found: {checkpoint_path}")
                continue
            
            # Load the checkpoint
            checkpoint = torch.load(checkpoint_path, map_location=device)
            
            # Create a new model and load the state dict
            model = smp.Unet(encoder_name = 'resnet34',encoder_weights='imagenet').to(device)#UNet().to(device)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.eval()  # Set to evaluation mode
            
            # Store the loaded model and additional info
            loaded_models[timestamp] = {
                'model': model,
                'epoch': checkpoint.get('epoch', 'Unknown'),
                'loss_history': checkpoint.get('loss_history', []),
                'file_path': checkpoint_path
            }


                        
        except Exception as e:
            print(f"Failed to load model from {timestamp}: {str(e)}")
    
    return loaded_models

def find_all_training_timestamps(base_path="C:\\AuroraProject\\SkyFinder\\saved_models"):
    """Find all training timestamp folders automatically"""
    import glob
    
    pattern = os.path.join(base_path, "training_short_*")
    folders = glob.glob(pattern)
    
    timestamps = []
    for folder in folders:
        folder_name = os.path.basename(folder)
        # Extract timestamp from folder name
        if folder_name.startswith("training_short_"):
            timestamp = folder_name.replace("training_short_", "")
            timestamps.append(timestamp)
    
    return sorted(timestamps)  # Return sorted by timestamp

def load_all_available_models(base_path="C:\\AuroraProject\\SkyFinder\\saved_models"):
    """Load all models from all available timestamp folders"""
    timestamps = find_all_training_timestamps(base_path)
    print(f"Found {len(timestamps)} training folders: {timestamps}")
    return load_models_from_timestamps(timestamps, base_path)

def calculate_iou(pred_mask, true_mask):
    """Calculate Intersection over Union"""
    intersection = np.logical_and(pred_mask, true_mask).sum()
    union = np.logical_or(pred_mask, true_mask).sum()
    return intersection / union if union != 0 else 0

def calculate_dice(pred_mask, true_mask):
    """Calculate Dice coefficient (F1 score)"""
    intersection = np.logical_and(pred_mask, true_mask).sum()
    return (2. * intersection) / (pred_mask.sum() + true_mask.sum()) if (pred_mask.sum() + true_mask.sum()) != 0 else 0

def calculate_accuracy(pred_mask, true_mask):
    """Calculate pixel-wise accuracy"""
    return accuracy_score(true_mask.flatten(), pred_mask.flatten())

def evaluate_model_on_dataset(model, dataset, device='cpu', max_samples=None):
    """
    Evaluate a single model on the entire dataset
    """
    model.eval()
    iou_scores = []
    dice_scores = []
    accuracy_scores = []
    
    num_samples = len(dataset) if max_samples is None else min(max_samples, len(dataset))
    
    with torch.no_grad():
        for i in tqdm(range(num_samples), desc=f"Evaluating model"):
            try:
                # Get image and true mask
                image, true_mask = dataset[i]
                
                # Prepare image for model (add batch dimension)
                image_batch = image.unsqueeze(0).to(device)
                
                # Get prediction
                output = model(image_batch)
                pred_mask = (torch.sigmoid(output) > 0.5).float().squeeze().cpu().numpy()
                
                # Convert true mask to numpy
                true_mask_np = true_mask.cpu().numpy() if torch.is_tensor(true_mask) else true_mask
                
                # Ensure masks are binary
                pred_mask_binary = (pred_mask > 0.5).astype(np.uint8)
                true_mask_binary = (true_mask_np > 0.5).astype(np.uint8)
                
                # Calculate metrics
                iou = calculate_iou(pred_mask_binary, true_mask_binary)
                dice = calculate_dice(pred_mask_binary, true_mask_binary)
                accuracy = calculate_accuracy(pred_mask_binary, true_mask_binary)
                
                iou_scores.append(iou)
                dice_scores.append(dice)
                accuracy_scores.append(accuracy)
                
            except Exception as e:
                print(f"Error processing sample {i}: {e}")
                continue
    
    return {
        'iou_mean': np.mean(iou_scores),
        'iou_std': np.std(iou_scores),
        'dice_mean': np.mean(dice_scores),
        'dice_std': np.std(dice_scores),
        'accuracy_mean': np.mean(accuracy_scores),
        'accuracy_std': np.std(accuracy_scores),
        'samples_evaluated': len(iou_scores)
    }

def evaluate_all_models(models_dict, dataset, device='cpu', max_samples_per_model=None):
    """
    Evaluate all models in the models_dict on the dataset
    """
    results = []
    
    for timestamp, model_info in models_dict.items():
        print(f"\n🔍 Evaluating model: {timestamp} (Epoch {model_info['epoch']})")
        
        model = model_info['model']
        metrics = evaluate_model_on_dataset(model, dataset, device, max_samples_per_model)
        
        result_row = {
            'timestamp': timestamp,
            'epoch': model_info['epoch'],
            **metrics
        }
        
        results.append(result_row)
        
        print(f"✅ {timestamp} - IoU: {metrics['iou_mean']:.4f} ± {metrics['iou_std']:.4f}, "
              f"Dice: {metrics['dice_mean']:.4f} ± {metrics['dice_std']:.4f}, "
              f"Accuracy: {metrics['accuracy_mean']:.4f} ± {metrics['accuracy_std']:.4f}")
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Sort by epoch for better plotting
    if 'epoch' in df.columns and df['epoch'].dtype != 'object':
        df = df.sort_values('epoch')
    else:
        df = df.sort_values('timestamp')
    
    return df

def plot_metrics_comparison(results_df, save_path=None):
    """
    Create comparison plots for all metrics
    """    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Model Performance Comparison Across Training Checkpoints', fontsize=16)
    
    # Plot 1: IoU comparison
    axes[0, 0].errorbar(range(len(results_df)), results_df['iou_mean'], 
                       yerr=results_df['iou_std'], fmt='o-', capsize=5, color='blue', alpha=0.7)
    axes[0, 0].set_title('IoU Score vs Checkpoint')
    axes[0, 0].set_xlabel('Checkpoint Index')
    axes[0, 0].set_ylabel('IoU Score')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Dice comparison
    axes[0, 1].errorbar(range(len(results_df)), results_df['dice_mean'], 
                       yerr=results_df['dice_std'], fmt='o-', capsize=5, color='green', alpha=0.7)
    axes[0, 1].set_title('Dice Coefficient vs Checkpoint')
    axes[0, 1].set_xlabel('Checkpoint Index')
    axes[0, 1].set_ylabel('Dice Score')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Accuracy comparison
    axes[1, 0].errorbar(range(len(results_df)), results_df['accuracy_mean'], 
                       yerr=results_df['accuracy_std'], fmt='o-', capsize=5, color='red', alpha=0.7)
    axes[1, 0].set_title('Accuracy vs Checkpoint')
    axes[1, 0].set_xlabel('Checkpoint Index')
    axes[1, 0].set_ylabel('Accuracy')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: All metrics together
    x_pos = range(len(results_df))
    axes[1, 1].plot(x_pos, results_df['iou_mean'], 'o-', label='IoU', color='blue')
    axes[1, 1].plot(x_pos, results_df['dice_mean'], 'o-', label='Dice', color='green')
    axes[1, 1].plot(x_pos, results_df['accuracy_mean'], 'o-', label='Accuracy', color='red')
    axes[1, 1].set_title('All Metrics Comparison')
    axes[1, 1].set_xlabel('Checkpoint Index')
    axes[1, 1].set_ylabel('Score')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    # Add checkpoint labels to x-axis
    for ax in axes.flat:
        if len(results_df) <= 10:  # Only label if not too many checkpoints
            ax.set_xticks(range(len(results_df)))
            ax.set_xticklabels([f"E{row.epoch}\n{row.timestamp[-6:]}" for row in results_df.itertuples()], 
                             rotation=45, fontsize=8)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"📊 Plot saved to: {save_path}")
    
    plt.show()
    
    return fig

# Complete evaluation pipeline
def run_complete_evaluation(timestamp_list=None, max_samples=1000):
    """
    Complete evaluation pipeline
    """
    # Load models (use all available if no specific list provided)
    if timestamp_list is None:
        models_dict = load_all_available_models()
    else:
        models_dict = load_models_from_timestamps(timestamp_list)
    
    if not models_dict:
        print("❌ No models loaded! Check your timestamps or base path.")
        return None
    
    print(f"📈 Loaded {len(models_dict)} models for evaluation")
    
    # Create dataset for evaluation (you might want a validation split)
    eval_dataset = SkyFinderDataset(
        root_dir=SKYFINDER_DATASET_PATH,
        camera_ids=UNPACKED_CAMERA_IDS,
        transform=transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    )
    
    # Evaluate all models
    results_df = evaluate_all_models(models_dict, eval_dataset, device, max_samples)
    
    # Display results
    print("\n" + "="*80)
    print("📊 FINAL RESULTS SUMMARY")
    print("="*80)
    print(results_df.round(4))
    
    # Create plots
    plot_save_path = os.path.join(SKYFINDER_DATASET_PATH, "model_comparison_plot.png")
    plot_metrics_comparison(results_df, plot_save_path)
    
    # Save results to CSV
    csv_save_path = os.path.join(SKYFINDER_DATASET_PATH, "model_evaluation_results.csv")
    results_df.to_csv(csv_save_path, index=False)
    print(f"💾 Results saved to: {csv_save_path}")
    
    return results_df

if __name__ == '__main__':
    results = run_complete_evaluation()  # This will load all available models
