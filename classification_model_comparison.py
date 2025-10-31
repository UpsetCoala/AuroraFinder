# -*- coding: utf-8 -*-
"""Aurora Classifier Evaluation Script (Fixed for Single Class)

This script evaluates trained aurora classification models on the test dataset.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import os
import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import warnings


# Import the dataset class from your training script
class AuroraClassificationDataset:
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform or self.get_default_transform()

    def get_default_transform(self):
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]

        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(label, dtype=torch.float32), img_path


def create_pretrained_aurora_classifier(backbone='resnet34'):
    """Create classifier with pre-trained backbone (same as training script)"""
    import torchvision
    if backbone == 'resnet34':
        model = torchvision.models.resnet34(pretrained=False)
        model.fc = nn.Linear(512, 1)
    elif backbone == 'efficientnet_b0':
        model = torchvision.models.efficientnet_b0(pretrained=False)
        model.classifier[1] = nn.Linear(1280, 1)
    elif backbone == 'mobilenet_v3':
        model = torchvision.models.mobilenet_v3_small(pretrained=False)
        model.classifier[3] = nn.Linear(1024, 1)
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")

    return model


def load_model(model_path, backbone='resnet34', device='cuda'):
    """Load trained model"""
    model = create_pretrained_aurora_classifier(backbone)

    # Load weights
    checkpoint = torch.load(model_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model.to(device)
    model.eval()
    return model


def get_model_config(model_dir):
    """Extract configuration from model directory"""
    config_path = os.path.join(model_dir, "config.json")
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            return json.load(f)
    return {}


def find_model_files(model_dir):
    """Find model checkpoint files in a directory"""
    possible_files = [
        "checkpoint.pth",  # Full checkpoint
        "model_weights.pth"  # Weights only
    ]

    for file in possible_files:
        file_path = os.path.join(model_dir, file)
        if os.path.exists(file_path):
            return file_path

    # If no standard files found, look for any .pth file
    pth_files = [f for f in os.listdir(model_dir) if f.endswith('.pth')]
    if pth_files:
        return os.path.join(model_dir, pth_files[0])

    return None


def evaluate_model(model, test_loader, device='cuda'):
    """Evaluate model and return predictions and metrics"""
    model.eval()

    all_predictions = []
    all_probabilities = []
    all_labels = []
    all_paths = []

    with torch.no_grad():
        for images, labels, paths in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images).squeeze()
            probabilities = torch.sigmoid(outputs).cpu().numpy()
            predictions = (probabilities > 0.5).astype(int)

            all_predictions.extend(predictions)
            all_probabilities.extend(probabilities)
            all_labels.extend(labels.cpu().numpy())
            all_paths.extend(paths)

    return all_predictions, all_probabilities, all_labels, all_paths


def calculate_metrics(labels, predictions, probabilities):
    """Calculate comprehensive evaluation metrics with single-class handling"""
    metrics = {}

    # Convert to numpy arrays for sklearn
    labels_np = np.array(labels)
    predictions_np = np.array(predictions)
    probabilities_np = np.array(probabilities)

    # Basic metrics
    metrics['accuracy'] = accuracy_score(labels_np, predictions_np)

    # Handle single-class cases for precision, recall, f1
    unique_classes = np.unique(labels_np)
    if len(unique_classes) == 1:
        # Single class case
        single_class = unique_classes[0]
        metrics['precision'] = 1.0 if np.all(predictions_np == single_class) else 0.0
        metrics['recall'] = 1.0
        metrics['f1_score'] = 1.0 if np.all(predictions_np == single_class) else 0.0
        metrics['auc_roc'] = 0.5  # Not defined for single class, set to 0.5
        metrics['specificity'] = 1.0 if np.all(predictions_np == single_class) else 0.0
        metrics['false_positive_rate'] = 0.0
        metrics['false_negative_rate'] = 0.0 if np.all(predictions_np == single_class) else 1.0

        # Create a proper 2x2 confusion matrix even for single class
        if single_class == 0:
            metrics['confusion_matrix'] = np.array([
                [len(labels_np), 0],  # TN, FP
                [0, 0]  # FN, TP
            ])
        else:  # single_class == 1
            metrics['confusion_matrix'] = np.array([
                [0, 0],  # TN, FP
                [0, len(labels_np)]  # FN, TP
            ])

    else:
        # Multi-class case (normal scenario)
        metrics['precision'] = precision_score(labels_np, predictions_np, zero_division=0)
        metrics['recall'] = recall_score(labels_np, predictions_np, zero_division=0)
        metrics['f1_score'] = f1_score(labels_np, predictions_np, zero_division=0)

        # AUC-ROC
        try:
            metrics['auc_roc'] = roc_auc_score(labels_np, probabilities_np)
        except:
            metrics['auc_roc'] = 0.5

        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(labels_np, predictions_np)

        # Additional metrics
        tn, fp, fn, tp = metrics['confusion_matrix'].ravel()
        metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        metrics['false_positive_rate'] = fp / (fp + tn) if (fp + tn) > 0 else 0
        metrics['false_negative_rate'] = fn / (fn + tp) if (fn + tp) > 0 else 0

    # Class distribution info
    metrics['class_distribution'] = {
        'total_samples': len(labels_np),
        'class_0_count': np.sum(labels_np == 0),
        'class_1_count': np.sum(labels_np == 1),
        'pred_class_0_count': np.sum(predictions_np == 0),
        'pred_class_1_count': np.sum(predictions_np == 1)
    }

    return metrics


def plot_confusion_matrix(conf_matrix, class_names=['Non-Aurora', 'Aurora'], save_path=None):
    """Plot confusion matrix"""
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')

    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close()  # Close to avoid displaying all plots


def plot_predictions_examples(all_paths, all_predictions, all_labels, all_probabilities,
                              num_examples=10, save_dir=None, model_name=""):
    """Plot example predictions (correct and incorrect)"""
    # Find correct and incorrect predictions
    correct_indices = []
    incorrect_indices = []

    for i, (pred, true, prob) in enumerate(zip(all_predictions, all_labels, all_probabilities)):
        if pred == true:
            correct_indices.append((i, prob, true))
        else:
            incorrect_indices.append((i, prob, true))

    # Sort by confidence
    correct_indices.sort(key=lambda x: abs(x[1] - 0.5), reverse=True)
    incorrect_indices.sort(key=lambda x: abs(x[1] - 0.5), reverse=True)

    # Plot correct predictions
    if correct_indices:
        fig, axes = plt.subplots(2, 5, figsize=(15, 6))
        axes = axes.ravel()

        for idx, (img_idx, prob, true_label) in enumerate(correct_indices[:10]):
            if idx >= len(axes):
                break
            img_path = all_paths[img_idx]
            try:
                img = Image.open(img_path)
                axes[idx].imshow(img)
                axes[idx].set_title(f"True: {true_label}, Pred: {int(prob > 0.5)}\nProb: {prob:.3f}")
                axes[idx].axis('off')

                # Color code based on correctness
                color = 'green' if (prob > 0.5) == true_label else 'red'
                axes[idx].patch.set_edgecolor(color)
                axes[idx].patch.set_linewidth(3)
            except Exception as e:
                print(f"Could not load image {img_path}: {e}")
                axes[idx].axis('off')

        plt.tight_layout()
        if save_dir:
            plt.savefig(os.path.join(save_dir, f'{model_name}_correct_predictions.png'),
                        bbox_inches='tight', dpi=300)
        plt.close()

    # Plot incorrect predictions
    if incorrect_indices:
        fig, axes = plt.subplots(2, 5, figsize=(15, 6))
        axes = axes.ravel()

        for idx, (img_idx, prob, true_label) in enumerate(incorrect_indices[:10]):
            if idx >= len(axes):
                break
            img_path = all_paths[img_idx]
            try:
                img = Image.open(img_path)
                axes[idx].imshow(img)
                axes[idx].set_title(f"True: {true_label}, Pred: {int(prob > 0.5)}\nProb: {prob:.3f}")
                axes[idx].axis('off')

                axes[idx].patch.set_edgecolor('red')
                axes[idx].patch.set_linewidth(3)
            except Exception as e:
                print(f"Could not load image {img_path}: {e}")
                axes[idx].axis('off')

        plt.tight_layout()
        if save_dir:
            plt.savefig(os.path.join(save_dir, f'{model_name}_incorrect_predictions.png'),
                        bbox_inches='tight', dpi=300)
        plt.close()


def create_test_dataset(aurora_folder, non_aurora_folder):
    """Create test dataset from the training folders"""
    # Get all file paths with image extensions
    aurora_paths = []
    non_aurora_paths = []

    if os.path.exists(aurora_folder):
        aurora_paths = [os.path.join(aurora_folder, f) for f in os.listdir(aurora_folder)
                        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]

    if os.path.exists(non_aurora_folder):
        non_aurora_paths = [os.path.join(non_aurora_folder, f) for f in os.listdir(non_aurora_folder)
                            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]

    # Combine paths and labels
    test_paths = aurora_paths + non_aurora_paths
    test_labels = [1] * len(aurora_paths) + [0] * len(non_aurora_paths)

    print(f"Dataset Stats:")
    print(f"   Aurora images: {len(aurora_paths)}")
    print(f"   Non-Aurora images: {len(non_aurora_paths)}")
    print(f"   Total images: {len(test_paths)}")

    if len(test_paths) == 0:
        raise ValueError("No images found in the specified folders!")

    # Create dataset
    test_dataset = AuroraClassificationDataset(test_paths, test_labels)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    return test_loader, test_paths, test_labels


def evaluate_single_model(model_dir, test_loader, device, aurora_folder, non_aurora_folder, results_base_dir):
    """Evaluate a single model and save results"""
    model_name = os.path.basename(model_dir)
    print(f"\n{'=' * 60}")
    print(f"Evaluating model: {model_name}")
    print(f"{'=' * 60}")

    # Create results directory for this model
    model_results_dir = os.path.join(results_base_dir, model_name)
    os.makedirs(model_results_dir, exist_ok=True)

    try:
        # Get model configuration
        config = get_model_config(model_dir)
        backbone = config.get('backbone', 'resnet34')  # Default to resnet34

        # Find model file
        model_path = find_model_files(model_dir)
        if not model_path:
            print(f"Warning: No model file found in {model_dir}")
            return None

        # Load model
        model = load_model(model_path, backbone, device)
        print(f"Model loaded successfully! Backbone: {backbone}")

        # Evaluate model
        predictions, probabilities, true_labels, image_paths = evaluate_model(model, test_loader, device)

        # Calculate metrics
        metrics = calculate_metrics(true_labels, predictions, probabilities)

        # Print results
        print(f"\nResults for {model_name}:")
        print(f"Accuracy:    {metrics['accuracy']:.4f}")
        print(f"Precision:   {metrics['precision']:.4f}")
        print(f"Recall:      {metrics['recall']:.4f}")
        print(f"F1-Score:    {metrics['f1_score']:.4f}")
        print(f"AUC-ROC:     {metrics['auc_roc']:.4f}")

        # Save results
        results = {
            'model_name': model_name,
            'model_path': model_dir,
            'backbone': backbone,
            'config': config,
            'metrics': metrics,
            'predictions': predictions,
            'probabilities': probabilities,
            'true_labels': true_labels,
            'image_paths': image_paths
        }

        # Save numerical results
        with open(os.path.join(model_results_dir, 'evaluation_results.json'), 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            json_results = {
                'model_name': model_name,
                'model_path': model_dir,
                'backbone': backbone,
                'config': config,
                'metrics': {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                            for k, v in metrics.items()},
                'predictions': predictions,
                'probabilities': probabilities,
                'true_labels': true_labels,
                'image_paths': image_paths
            }
            json.dump(json_results, f, indent=4)

        # Plot confusion matrix
        plot_confusion_matrix(metrics['confusion_matrix'],
                              save_path=os.path.join(model_results_dir, 'confusion_matrix.png'))

        # Plot example predictions
        plot_predictions_examples(image_paths, predictions, true_labels, probabilities,
                                  save_dir=model_results_dir, model_name=model_name)

        # Count misclassified
        misclassified = sum(1 for pred, true in zip(predictions, true_labels) if pred != true)
        print(f"Misclassified images: {misclassified}/{len(predictions)}")

        return results

    except Exception as e:
        print(f"Error evaluating model {model_name}: {e}")
        return None


def main():
    # Configuration
    MODELS_BASE_DIR = 'C:\\Users\\dundu\\PycharmProjects\\PythonProject3\\classifier_models'  # Update this path
    AURORA_FOLDER = 'C:\\AuroraProject\\SkyFinder\\2nd_dataset\\aurora'  # Update this
    NON_AURORA_FOLDER = 'C:\\AuroraProject\\SkyFinder\\2nd_dataset\\non_aurora'  # Update this
    SAVE_RESULTS_BASE_DIR = 'C:\\Users\\dundu\\PycharmProjects\\PythonProject3\\model_comparison_results'

    # Create base results directory with timestamp
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    SAVE_RESULTS_DIR = os.path.join(SAVE_RESULTS_BASE_DIR, f"comparison_{timestamp}")
    os.makedirs(SAVE_RESULTS_DIR, exist_ok=True)

    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create test dataset (once for all models)
    print("Preparing test dataset...")
    try:
        test_loader, test_paths, test_labels = create_test_dataset(AURORA_FOLDER, NON_AURORA_FOLDER)
    except Exception as e:
        print(f"Error creating dataset: {e}")
        return

    # Find all model directories
    model_dirs = []
    for item in os.listdir(MODELS_BASE_DIR):
        item_path = os.path.join(MODELS_BASE_DIR, item)
        if os.path.isdir(item_path) and item.startswith('aurora_classifier_'):
            model_dirs.append(item_path)

    if not model_dirs:
        print(f"No model directories found in {MODELS_BASE_DIR}")
        return

    print(f"Found {len(model_dirs)} models to evaluate:")
    for model_dir in model_dirs:
        print(f"  - {os.path.basename(model_dir)}")

    # Evaluate all models
    all_results = []
    for model_dir in model_dirs:
        results = evaluate_single_model(model_dir, test_loader, device, AURORA_FOLDER,
                                        NON_AURORA_FOLDER, SAVE_RESULTS_DIR)
        if results:
            all_results.append(results)

    # Create comparison summary
    if all_results:
        print(f"\n{'=' * 80}")
        print("MODEL COMPARISON SUMMARY")
        print(f"{'=' * 80}")

        # Create summary table
        summary_data = []
        for result in all_results:
            metrics = result['metrics']
            summary_data.append({
                'Model': result['model_name'],
                'Accuracy': f"{metrics['accuracy']:.4f}",
                'Precision': f"{metrics['precision']:.4f}",
                'Recall': f"{metrics['recall']:.4f}",
                'F1-Score': f"{metrics['f1_score']:.4f}",
                'AUC-ROC': f"{metrics['auc_roc']:.4f}",
                'Backbone': result['backbone']
            })

        # Print summary table
        print("\nPerformance Comparison:")
        print("-" * 100)
        print(
            f"{'Model':<30} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'AUC-ROC':<10} {'Backbone':<15}")
        print("-" * 100)
        for row in summary_data:
            print(
                f"{row['Model']:<30} {row['Accuracy']:<10} {row['Precision']:<10} {row['Recall']:<10} {row['F1-Score']:<10} {row['AUC-ROC']:<10} {row['Backbone']:<15}")

        # Save summary to CSV
        import pandas as pd
        df = pd.DataFrame(summary_data)
        summary_path = os.path.join(SAVE_RESULTS_DIR, 'model_comparison_summary.csv')
        df.to_csv(summary_path, index=False)
        print(f"\nComparison summary saved to: {summary_path}")

        # Find best model
        best_model = max(all_results, key=lambda x: x['metrics']['f1_score'])
        print(f"\nBest model (by F1-Score): {best_model['model_name']}")
        print(f"F1-Score: {best_model['metrics']['f1_score']:.4f}")

    print(f"\nAll results saved to: {SAVE_RESULTS_DIR}")


if __name__ == '__main__':
    # Suppress warnings for cleaner output
    warnings.filterwarnings('ignore', category=UserWarning)

    main()