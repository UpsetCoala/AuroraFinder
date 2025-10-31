import torch
import numpy as np
import torchvision
from tqdm import tqdm
import json
from collections import defaultdict
import os
from PIL import Image
import torchvision.transforms as transforms


class AuroraAdjustmentRanker:
    def __init__(self, model_path, device='cuda'):
        self.device = device
        self.model = self.load_model(model_path)
        self.model.eval()

    def load_model(self, model_path):
        """Load trained classifier model"""
        model = torchvision.models.resnet34(pretrained=False)
        model.fc = torch.nn.Linear(512, 1)

        checkpoint = torch.load(model_path, map_location='cpu')
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

        return model.to(self.device)

    def apply_adjustments(self, image, adjustments):
        """Apply adjustment parameters to image with error handling"""
        try:
            brightness, contrast, saturation, sharpness, color_r, color_g, color_b = adjustments

            # Apply enhancements
            from PIL import ImageEnhance

            enhancer = ImageEnhance.Brightness(image)
            image = enhancer.enhance(brightness)

            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(contrast)

            enhancer = ImageEnhance.Color(image)
            image = enhancer.enhance(saturation)

            enhancer = ImageEnhance.Sharpness(image)
            image = enhancer.enhance(sharpness)

            # Color balance - convert to array and ensure proper types
            img_array = np.array(image).astype(np.float32)

            # Apply color balance with clipping to valid range
            img_array[:, :, 0] = np.clip(img_array[:, :, 0] * color_r, 0, 255)  # Red
            img_array[:, :, 1] = np.clip(img_array[:, :, 1] * color_g, 0, 255)  # Green
            img_array[:, :, 2] = np.clip(img_array[:, :, 2] * color_b, 0, 255)  # Blue

            # Convert back to uint8 and ensure it's a proper image
            result_array = img_array.astype(np.uint8)
            result_image = Image.fromarray(result_array)

            return result_image

        except Exception as e:
            print(f"Error in apply_adjustments: {e}")
            print(f"Adjustments: {adjustments}")
            # Return original image as fallback
            return image

    def predict_image(self, image_tensor):
        """Get model prediction"""
        with torch.no_grad():
            output = self.model(image_tensor).squeeze()
            probability = torch.sigmoid(output).item()
            return probability

    def evaluate_adjustment_set(self, adjustments, aurora_folder, non_aurora_folder, num_samples=100):
        """Evaluate how well an adjustment set works across the dataset"""
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        scores = {
            'aurora_correct': 0,
            'non_aurora_correct': 0,
            'total_tested': 0,
            'aurora_confidence': [],
            'non_aurora_confidence': []
        }

        # Sample aurora images
        aurora_files = [os.path.join(aurora_folder, f) for f in os.listdir(aurora_folder)
                        if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        aurora_samples = np.random.choice(aurora_files, min(num_samples, len(aurora_files)), replace=False)

        for img_path in tqdm(aurora_samples, desc="Testing aurora images", leave=False):
            try:
                image = Image.open(img_path).convert('RGB')
                adjusted_image = self.apply_adjustments(image, adjustments)
                image_tensor = transform(adjusted_image).unsqueeze(0).to(self.device)

                prob = self.predict_image(image_tensor)
                scores['aurora_confidence'].append(prob)

                if prob > 0.5:  # Correctly classified as aurora
                    scores['aurora_correct'] += 1
                scores['total_tested'] += 1

            except Exception as e:
                print(f"Error processing aurora image {img_path}: {e}")
                continue

        # Sample non-aurora images
        non_aurora_files = [os.path.join(non_aurora_folder, f) for f in os.listdir(non_aurora_folder)
                            if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        non_aurora_samples = np.random.choice(non_aurora_files, min(num_samples, len(non_aurora_files)), replace=False)

        for img_path in tqdm(non_aurora_samples, desc="Testing non-aurora images", leave=False):
            try:
                image = Image.open(img_path).convert('RGB')
                adjusted_image = self.apply_adjustments(image, adjustments)
                image_tensor = transform(adjusted_image).unsqueeze(0).to(self.device)

                prob = self.predict_image(image_tensor)
                scores['non_aurora_confidence'].append(prob)

                if prob <= 0.5:  # Correctly classified as non-aurora
                    scores['non_aurora_correct'] += 1
                scores['total_tested'] += 1

            except Exception as e:
                print(f"Error processing non-aurora image {img_path}: {e}")
                continue

        # Calculate metrics with safe division
        aurora_sample_count = len(aurora_samples)
        non_aurora_sample_count = len(non_aurora_samples)

        aurora_accuracy = scores['aurora_correct'] / aurora_sample_count if aurora_sample_count > 0 else 0
        non_aurora_accuracy = scores[
                                  'non_aurora_correct'] / non_aurora_sample_count if non_aurora_sample_count > 0 else 0
        overall_accuracy = (scores['aurora_correct'] + scores['non_aurora_correct']) / scores['total_tested'] if scores[
                                                                                                                     'total_tested'] > 0 else 0

        # Calculate averages safely
        avg_aurora_confidence = np.mean(scores['aurora_confidence']) if scores['aurora_confidence'] else 0
        avg_non_aurora_confidence = np.mean(scores['non_aurora_confidence']) if scores['non_aurora_confidence'] else 0

        # Combined score (you can tweak this weighting)
        confidence_separation = avg_aurora_confidence - avg_non_aurora_confidence

        combined_score = (
                overall_accuracy * 0.4 +
                aurora_accuracy * 0.3 +  # Maybe aurora detection is more important
                non_aurora_accuracy * 0.3 +
                max(0, confidence_separation) * 0.2  # Only reward positive separation
        )

        return {
            'adjustments': adjustments,
            'overall_accuracy': overall_accuracy,
            'aurora_accuracy': aurora_accuracy,
            'non_aurora_accuracy': non_aurora_accuracy,
            'avg_aurora_confidence': avg_aurora_confidence,
            'avg_non_aurora_confidence': avg_non_aurora_confidence,
            'confidence_separation': confidence_separation,
            'combined_score': combined_score
        }


class AdjustmentGenerator:
    def __init__(self):
        # Define reasonable ranges for each parameter (based on your photo editor)
        self.param_ranges = {
            'brightness': (0.7, 1.8),  # Your exposure adjustments
            'contrast': (0.8, 2.0),  # Your contrast slider
            'saturation': (0.6, 1.8),  # Color intensity
            'sharpness': (0.8, 2.5),  # Your "detail" slider
            'color_r': (0.9, 1.1),  # Red balance
            'color_g': (0.9, 1.2),  # Green balance (aurora is green!)
            'color_b': (0.9, 1.1)  # Blue balance
        }

    def generate_random_adjustments(self, n=100):
        """Generate random adjustment sets"""
        adjustments_list = []

        for _ in range(n):
            adjustments = [
                np.random.uniform(*self.param_ranges['brightness']),
                np.random.uniform(*self.param_ranges['contrast']),
                np.random.uniform(*self.param_ranges['saturation']),
                np.random.uniform(*self.param_ranges['sharpness']),
                np.random.uniform(*self.param_ranges['color_r']),
                np.random.uniform(*self.param_ranges['color_g']),
                np.random.uniform(*self.param_ranges['color_b'])
            ]
            adjustments_list.append(adjustments)

        return adjustments_list

    def generate_smart_adjustments(self, n=50):
        """Generate adjustments biased towards aurora enhancement"""
        smart_adjustments = []

        # Aurora-favoring adjustments (based on your manual editing)
        aurora_biases = [
            # High contrast, enhanced greens
            [1.2, 1.6, 1.3, 1.8, 0.95, 1.15, 1.0],  # Your typical aurora settings
            [1.4, 1.8, 1.1, 2.0, 1.0, 1.2, 0.95],  # High contrast, green boost
            [1.1, 1.4, 1.5, 1.5, 0.9, 1.1, 1.05],  # Colorful, sharp
            # Add more based on your experience...
        ]

        # Start with known good biases
        smart_adjustments.extend(aurora_biases)

        # Generate variations around good settings
        for base in aurora_biases:
            for _ in range(n // len(aurora_biases)):
                variation = [
                    np.clip(base[0] + np.random.normal(0, 0.1), *self.param_ranges['brightness']),
                    np.clip(base[1] + np.random.normal(0, 0.1), *self.param_ranges['contrast']),
                    np.clip(base[2] + np.random.normal(0, 0.1), *self.param_ranges['saturation']),
                    np.clip(base[3] + np.random.normal(0, 0.2), *self.param_ranges['sharpness']),
                    np.clip(base[4] + np.random.normal(0, 0.05), *self.param_ranges['color_r']),
                    np.clip(base[5] + np.random.normal(0, 0.05), *self.param_ranges['color_g']),
                    np.clip(base[6] + np.random.normal(0, 0.05), *self.param_ranges['color_b'])
                ]
                smart_adjustments.append(variation)

        return smart_adjustments[:n]


def rank_adjustment_sets(model_path, aurora_folder, non_aurora_folder,
                         num_adjustments=200, num_test_samples=50):
    """
    Main pipeline: Load model and rank adjustment sets
    """
    print("Starting adjustment ranking pipeline...")

    # Initialize
    ranker = AuroraAdjustmentRanker(model_path)
    generator = AdjustmentGenerator()

    # Generate adjustment sets
    print("Generating adjustment sets...")
    random_adjustments = generator.generate_random_adjustments(num_adjustments // 2)
    smart_adjustments = generator.generate_smart_adjustments(num_adjustments // 2)
    all_adjustments = random_adjustments + smart_adjustments

    print(f"Testing {len(all_adjustments)} adjustment sets...")

    # Evaluate all adjustment sets with better error handling
    results = []
    problematic_adjustments = []

    for i, adjustments in enumerate(tqdm(all_adjustments, desc="Evaluating adjustments")):
        try:
            # Validate adjustments first
            if len(adjustments) != 7:
                print(f"Skipping invalid adjustment set {i}: wrong length {len(adjustments)}")
                problematic_adjustments.append((i, adjustments, "Wrong length"))
                continue

            if any(not isinstance(x, (int, float)) for x in adjustments):
                print(f"Skipping invalid adjustment set {i}: non-numeric values")
                problematic_adjustments.append((i, adjustments, "Non-numeric values"))
                continue

            result = ranker.evaluate_adjustment_set(
                adjustments, aurora_folder, non_aurora_folder, num_test_samples
            )
            results.append(result)

        except Exception as e:
            print(f"Failed to evaluate set {i}: {e}")
            problematic_adjustments.append((i, adjustments, str(e)))
            continue

    print(f"Successfully evaluated {len(results)}/{len(all_adjustments)} adjustment sets")
    if problematic_adjustments:
        print(f"{len(problematic_adjustments)} sets had issues")

    # Rank by combined score
    ranked_results = sorted(results, key=lambda x: x['combined_score'], reverse=True)

    # Take top 10
    top_10 = ranked_results[:10]

    print("\n TOP 10 ADJUSTMENT SETS:")
    print("=" * 80)
    for i, result in enumerate(top_10, 1):
        adj = result['adjustments']
        print(f"{i}. Score: {result['combined_score']:.4f}")
        print(f"   Overall Acc: {result['overall_accuracy']:.3f} | "
              f"Aurora Acc: {result['aurora_accuracy']:.3f} | "
              f"Non-Aurora Acc: {result['non_aurora_accuracy']:.3f}")
        print(f"   Brightness: {adj[0]:.3f}, Contrast: {adj[1]:.3f}, "
              f"Saturation: {adj[2]:.3f}, Sharpness: {adj[3]:.3f}")
        print(f"   Color Balance: R{adj[4]:.3f} G{adj[5]:.3f} B{adj[6]:.3f}")
        print(f"   Confidence: Aurora {result['avg_aurora_confidence']:.3f} vs "
              f"Non-Aurora {result['avg_non_aurora_confidence']:.3f}")
        print()

    return top_10


def save_ranking_results(top_results, output_file="top_adjustments.json"):
    """Save ranking results to JSON file"""
    results_dict = {
        'top_adjustments': [],
        'summary': {
            'total_tested': len(top_results),
            'best_score': top_results[0]['combined_score'] if top_results else 0
        }
    }

    for i, result in enumerate(top_results):
        adj = result['adjustments']
        results_dict['top_adjustments'].append({
            'rank': i + 1,
            'brightness': adj[0],
            'contrast': adj[1],
            'saturation': adj[2],
            'sharpness': adj[3],
            'color_red': adj[4],
            'color_green': adj[5],
            'color_blue': adj[6],
            'overall_accuracy': result['overall_accuracy'],
            'aurora_accuracy': result['aurora_accuracy'],
            'non_aurora_accuracy': result['non_aurora_accuracy'],
            'combined_score': result['combined_score']
        })

    with open(output_file, 'w') as f:
        json.dump(results_dict, f, indent=2)

    print(f"Results saved to {output_file}")
    return output_file


# Run the complete pipeline
if __name__ == "__main__":
    # Your paths
    AURORA_FOLDER = 'C:\\Users\\dundu\\Desktop\\photo_og\\contains' #"C:\\AuroraProject\\SkyFinder\\2nd_dataset\\aurora"
    NON_AURORA_FOLDER = 'C:\\Users\\dundu\\Desktop\\photo_og\\close' #"C:\\AuroraProject\\SkyFinder

    for
    MODEL_PATH = f"C:\\Users\\dundu\\PycharmProjects\\PythonProject3\\classifier_models\\{aurora_classifier_20251030_092444}\\checkpoint.pth"

    # Run ranking
    top_10_adjustments = rank_adjustment_sets(
        model_path=MODEL_PATH,
        aurora_folder=AURORA_FOLDER,
        non_aurora_folder=NON_AURORA_FOLDER,
        num_adjustments=150,  # Test 150 different parameter sets
        num_test_samples=80  # Use 80 images from each class for testing
    )

    # Save results
    save_ranking_results(top_10_adjustments, "best_aurora_adjustments.json")

    print("Pipeline completed! Check best_aurora_adjustments.json for results")