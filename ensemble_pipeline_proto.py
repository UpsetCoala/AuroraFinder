import torch
import torchvision
import torch.nn as nn
import segmentation_models_pytorch as smp
from torchvision import transforms
from PIL import Image
import numpy as np
import json
import os

# =============================
# 🔧 CONFIGURATION
# =============================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Hardcoded paths
SEGMENTER_PATH = r"C:\AuroraProject\SkyFinder\saved_models\fin\training_short_20251029_172132\checkpoint.pth"
CLASSIFIER_PATH = r"C:\Users\dundu\PycharmProjects\PythonProject3\classifier_models\aurora_classifier_20251030_092444\checkpoint.pth"
RATINGS_DIR = r"C:\AuroraProject\SkyFinder\saved_classifiers\ratings"
TEST_IMAGE_PATH = r"C:\Users\dundu\Desktop\IMG_20240419_230818.jpg"

# =============================
# 🧱 1. Load models
# =============================

# Segmentation model (SMP UNet)
segmenter = smp.Unet(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=3,
    classes=1,
    activation=None
).to(DEVICE)

segmenter_ckpt = torch.load(SEGMENTER_PATH, map_location=DEVICE)
segmenter.load_state_dict(segmenter_ckpt["model_state_dict"], strict=False)
segmenter.eval()

# Classifier model (ResNet34)
classifier = torchvision.models.resnet34(weights="IMAGENET1K_V1")
classifier.fc = nn.Linear(512, 1)
cls_ckpt = torch.load(CLASSIFIER_PATH, map_location=DEVICE)
classifier.load_state_dict(cls_ckpt["model_state_dict"], strict=False)
classifier.eval().to(DEVICE)

# =============================
# 🎨 2. Preprocessing
# =============================

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

def load_image(path):
    image = Image.open(path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)
    return image, tensor

# =============================
# 🩵 3. Segmentation → Mask
# =============================

def predict_mask(segmenter, image_tensor, threshold=0.5):
    with torch.no_grad():
        output = segmenter(image_tensor)
        mask = torch.sigmoid(output).cpu().squeeze().numpy()
        mask = (mask > threshold).astype(np.uint8)
    return mask

# =============================
# 🩵 4. Apply Mask to Image
# =============================

def apply_mask(image, mask):
    """Apply a binary mask to an image."""
    img_np = np.array(image)
    mask_resized = np.array(Image.fromarray((mask * 255).astype(np.uint8)).resize(image.size))
    mask_resized = mask_resized / 255.0
    masked = (img_np * np.expand_dims(mask_resized, axis=2)).astype(np.uint8)
    return Image.fromarray(masked)

# =============================
# 🌌 5. Enhancement (using classifier-specific JSON)
# =============================

def apply_aurora_enhancement(image, classifier_ckpt_path, ratings_dir):
    """Load matching JSON enhancement settings and apply."""
    timestamp = os.path.basename(os.path.dirname(classifier_ckpt_path)).replace("aurora_classifier_", "")
    json_path = os.path.join(ratings_dir, f"aurora_classifier_{timestamp}.json")

    if os.path.exists(json_path):
        with open(json_path, "r") as f:
            params = json.load(f)
        top_adj = params.get("top_adjustments", [])[0]
        print(f"✅ Loaded enhancement settings from {json_path}")
    else:
        print(f"⚠️ No enhancement settings found, skipping.")
        return image

    # Apply simple brightness/contrast adjustments
    img = np.array(image).astype(np.float32) / 255.0
    img = img * top_adj.get("contrast", 1.0)
    img = np.clip(img + top_adj.get("brightness", 0.0), 0, 1)
    img = np.power(img, 1.0 / max(top_adj.get("saturation", 1.0), 1e-3))
    img = np.clip(img, 0, 1)
    return Image.fromarray((img * 255).astype(np.uint8))

# =============================
# 🌠 6. Classification
# =============================

def classify_aurora(classifier, image):
    """Return True if aurora is detected."""
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    tensor = preprocess(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        output = torch.sigmoid(classifier(tensor))
    return bool(output.item() > 0.5)

# =============================
# 🚀 7. Execute Pipeline
# =============================

if __name__ == "__main__":
    print("🔹 Loading image...")
    image, tensor = load_image(TEST_IMAGE_PATH)

    print("🔹 Generating mask...")
    mask = predict_mask(segmenter, tensor)

    print("🔹 Applying mask...")
    masked = apply_mask(image, mask)

    print("🔹 Enhancing masked region...")
    enhanced = apply_aurora_enhancement(masked, CLASSIFIER_PATH, RATINGS_DIR)

    print("🔹 Running classification...")
    has_aurora = classify_aurora(classifier, enhanced)

    print(f"\n✅ Final result: {'Aurora detected 🌌' if has_aurora else 'No aurora detected 🚫'}")

    # Optional preview
    enhanced.show(title="Enhanced Masked Image")