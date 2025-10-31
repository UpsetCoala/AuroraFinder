import sys
import os
import torch
from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QHBoxLayout,
                             QPushButton, QLabel, QFileDialog, QComboBox,
                             QWidget, QProgressBar, QMessageBox, QSplitter,
                             QGroupBox, QFrame, QSizePolicy, QCheckBox)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer
from PyQt5.QtGui import QPixmap, QImage, QDragEnterEvent, QDropEvent
import numpy as np
from torch import nn
from torchvision import transforms
from PIL import Image, ImageFilter
import cv2
import segmentation_models_pytorch as smp
from mask_optimiser import optimize_mask, fix_mask_values

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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


class AuroraEnhancer:
    def __init__(self):
        self.default_settings = {
            'exposure_gain': 1.8,  # Exposure boost
            'brightness_offset': 25,  # Reduced from 30 to prevent negatives
            'contrast_factor': 1.4,  # Reduced from 1.6 to be safer
            'gamma': 0.7,  # Gamma for dark regions
            'clip_limit': 2.0,  # Reduced CLAHE aggressiveness
        }

    def apply_aurora_enhancement(self, image, settings=None):
        """
        Apply your manual editing workflow with safe numerical bounds
        """
        if settings is None:
            settings = self.default_settings

        if isinstance(image, Image.Image):
            img_array = np.array(image).astype(np.float32) / 255.0
        else:
            img_array = image.astype(np.float32) / 255.0

        # Step 1: Exposure adjustment with clamping
        img_enhanced = img_array * settings['exposure_gain']
        img_enhanced = np.clip(img_enhanced, 0.0, 1.0)  # Prevent overflow

        # Step 2: Brightness offset with safe bounds
        brightness_adj = settings['brightness_offset'] / 255.0
        img_enhanced = img_enhanced + brightness_adj
        img_enhanced = np.clip(img_enhanced, 0.0, 1.0)  # Critical: prevent negatives

        # Step 3: Contrast boost with safe bounds
        mean_val = np.mean(img_enhanced)
        img_enhanced = (img_enhanced - mean_val) * settings['contrast_factor'] + mean_val
        img_enhanced = np.clip(img_enhanced, 0.0, 1.0)  # Prevent overflow

        # Step 4: Gamma correction - only on positive values
        valid_mask = img_enhanced > 0
        if np.any(valid_mask):
            img_enhanced[valid_mask] = np.power(img_enhanced[valid_mask], settings['gamma'])

        # Step 5: CLAHE for local contrast
        img_enhanced = self.apply_clahe_safe(img_enhanced, clip_limit=settings['clip_limit'])

        # Final clamp to valid range
        img_enhanced = np.clip(img_enhanced, 0.0, 1.0)

        # Convert back to uint8
        result = (img_enhanced * 255).astype(np.uint8)

        if isinstance(image, Image.Image):
            return Image.fromarray(result)
        else:
            return result

    def apply_clahe_safe(self, image_float, clip_limit=2.0):
        """Safe CLAHE application with bounds checking"""
        try:
            # Ensure input is in valid range for CLAHE
            image_float = np.clip(image_float, 0.0, 1.0)

            if len(image_float.shape) == 3:
                # Convert to LAB color space
                lab_input = (image_float * 255).astype(np.uint8)
                lab = cv2.cvtColor(lab_input, cv2.COLOR_RGB2LAB)
                l, a, b = cv2.split(lab)

                # Apply CLAHE to L channel only
                clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
                l_enhanced = clahe.apply(l)

                # Merge back
                lab_enhanced = cv2.merge([l_enhanced, a, b])
                enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)
                return enhanced.astype(np.float32) / 255.0
            else:
                # Grayscale
                clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
                enhanced = clahe.apply((image_float * 255).astype(np.uint8))
                return enhanced.astype(np.float32) / 255.0

        except Exception as e:
            print(f" CLAHE failed, returning original: {e}")
            return image_float

    def is_dark_image(self, image):
        """More robust dark image detection"""
        if isinstance(image, Image.Image):
            gray = np.array(image.convert('L'))
        else:
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image

        avg_brightness = np.mean(gray)
        contrast = np.std(gray)

        # Consider both brightness and contrast for aurora conditions
        is_dark = avg_brightness < 80  # More conservative threshold
        low_contrast = contrast < 40  # Aurora often has low contrast

        return is_dark and low_contrast



# Global aurora enhancer instance
aurora_enhancer = AuroraEnhancer()


class HighQualityPredictionThread(QThread):
    finished = pyqtSignal(dict)
    progress = pyqtSignal(int)

    def __init__(self, model, image_path, original_size, device):
        super().__init__()
        self.model = model
        self.image_path = image_path
        self.original_size = original_size
        self.device = device

    def run(self):
        try:
            self.progress.emit(10)
            result = self.predict_high_quality_mask(
                self.image_path, self.model, self.original_size, self.device)
            self.progress.emit(100)
            self.finished.emit(result)
        except Exception as e:
            self.finished.emit({'error': str(e)})

    def predict_high_quality_mask(self, image_path, model, original_size, device):
        """Predict mask with high-quality resizing and aurora enhancement"""
        # Load image
        image = Image.open(image_path).convert("RGB")
        self.progress.emit(30)


        mask = self.predict_multiscale(image, model, device)
        self.progress.emit(70)

        # Resize mask to original dimensions with high quality
        mask_resized = Image.fromarray((mask * 255).astype(np.uint8))
        mask_resized = mask_resized.resize(original_size, Image.LANCZOS)  # High-quality resize

        self.progress.emit(90)

        return {
            'original_image': image,
            'enhanced_image': image,  # Keep enhanced version for display
            'prediction_mask': np.array(mask_resized) / 255.0,
            'sky_ratio': np.mean(mask),
            'image_path': image_path,
            'success': True,
        }

    def apply_aurora_enhancement(self, image):
        """Apply aurora enhancement only to appropriate dark images"""
        try:
            # Use the enhanced dark image detection

            print(f"🔦 Applying aurora enhancement to dark image")
            enhanced = aurora_enhancer.apply_aurora_enhancement(image)

            # Verify the enhancement worked
            if enhanced is not None and np.any(enhanced):
                return enhanced
            else:
                print(" Enhancement failed, using original")
                return image

        except Exception as e:
            print(f" Aurora enhancement error: {e}, using original image")
            return image

    def predict_multiscale(self, image, model, device):
        """Predict using multiple scales for better accuracy"""
        scales = [1.0]  # You can add more scales like [0.75, 1.0, 1.25]
        predictions = []

        for scale in scales:
            # Resize image to model input size (fixed at 256x256)
            scaled_image = image.resize((256, 256), Image.LANCZOS)

            # Transform
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

            image_tensor = transform(scaled_image).unsqueeze(0).to(device)

            # Predict
            model.eval()
            with torch.no_grad():
                output = model(image_tensor)
                probs = torch.sigmoid(output)
                mask = (probs > 0.7).float().squeeze().cpu().numpy()

            predictions.append(mask)

        # Average predictions (for multiple scales)
        if len(predictions) > 1:
            final_mask = np.mean(predictions, axis=0) > 0.5
        else:
            final_mask = predictions[0] > 0.5



        return final_mask.astype(np.uint8)

class DragDropLabel(QLabel):
    def __init__(self, text, parent=None):
        super().__init__(text, parent)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("""
            QLabel {
                border: 3px dashed #ccc;
                border-radius: 10px;
                padding: 20px;
                background-color: #f8f9fa;
                color: #6c757d;
                font-size: 14px;
            }
            QLabel:hover {
                border-color: #007bff;
                background-color: #e9ecef;
            }
        """)
        self.setMinimumSize(400, 300)
        self.setAcceptDrops(True)
        
    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            if len(urls) == 1 and urls[0].toLocalFile().lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                event.acceptProposedAction()
                self.setStyleSheet("""
                    QLabel {
                        border: 3px dashed #007bff;
                        border-radius: 10px;
                        padding: 20px;
                        background-color: #e3f2fd;
                        color: #007bff;
                        font-size: 14px;
                    }
                """)
    
    def dragLeaveEvent(self, event):
        self.setStyleSheet("""
            QLabel {
                border: 3px dashed #ccc;
                border-radius: 10px;
                padding: 20px;
                background-color: #f8f9fa;
                color: #6c757d;
                font-size: 14px;
            }
        """)
    
    def dropEvent(self, event: QDropEvent):
        self.setStyleSheet("""
            QLabel {
                border: 3px dashed #ccc;
                border-radius: 10px;
                padding: 20px;
                background-color: #f8f9fa;
                color: #6c757d;
                font-size: 14px;
            }
        """)
        
        urls = event.mimeData().urls()
        if urls:
            file_path = urls[0].toLocalFile()
            self.parent().parent().parent().parent().parent().load_image(file_path)

class SkySegmenterApp(QMainWindow):
    def __init__(self, models_dict, device):
        super().__init__()
        self.models_dict = models_dict
        self.device = device
        self.current_image_path = None
        self.current_prediction = None
        self.original_pixmap = None
        self.model_info = QLabel()
        self.init_ui()
        self.load_best_model()
        
    def init_ui(self):
        self.setWindowTitle("Sky Segmenter - High Quality")
        self.setGeometry(100, 100, 1200, 700)
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QHBoxLayout()
        central_widget.setLayout(main_layout)
        
        # Create panels
        left_panel = self.create_input_panel()
        right_panel = self.create_output_panel()
        
        # Splitter
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([400, 800])
        
        main_layout.addWidget(splitter)
        
        # Status bar
        self.statusBar().showMessage("Ready - Drag & drop an image or click Browse")

    def create_enhanced_visualization(self, original, enhanced, mask):
        """Create enhanced visualization showing both original and aurora-enhanced results"""
        # Create two visualizations: one with original, one with enhanced
        if hasattr(self, 'current_prediction') and self.current_prediction.get('aurora_enhanced', False):
            # Show both original and enhanced side by side in a single image
            width, height = original.size
            combined_width = width * 2
            combined_image = Image.new('RGB', (combined_width, height))

            # Original with overlay
            orig_with_overlay = self.apply_mask_overlay(np.array(original), mask, "Original")
            combined_image.paste(Image.fromarray(orig_with_overlay), (0, 0))

            # Enhanced with overlay (if enhancement was applied)
            if enhanced != original:
                enhanced_with_overlay = self.apply_mask_overlay(np.array(enhanced), mask, "Enhanced")
                combined_image.paste(Image.fromarray(enhanced_with_overlay), (width, 0))
            else:
                # If no enhancement, duplicate the original
                combined_image.paste(Image.fromarray(orig_with_overlay), (width, 0))

            return np.array(combined_image)
        else:
            # Standard single image visualization
            return self.apply_mask_overlay(np.array(original), mask, "Result")

    def apply_mask_overlay(self, image, mask, label):
        """Apply mask overlay to image with label"""
        overlay = image.copy()
        sky_mask = (mask > 0.5)

        # Apply blue tint to sky regions
        overlay[sky_mask] = overlay[sky_mask] * 0.6 + np.array([30, 144, 255]) * 0.4

        # Add border to highlight segmentation
        border_mask = self.create_border_mask(mask)
        overlay[border_mask] = [255, 255, 0]  # Yellow border

        # Add label text
        if label:
            overlay = self.add_image_label(overlay, label)

        return overlay.astype(np.uint8)

    def add_image_label(self, image, text):
        """Add text label to image"""
        img_pil = Image.fromarray(image)

        # You can add text using PIL if desired
        # For now, just return the image as-is
        # You can implement text overlay if needed

        return np.array(img_pil)

    def load_classifier_models(self, base_path="C:\\AuroraProject\\SkyFinder\\classifier_models"):
        classifier_dict = {}

        if not os.path.exists(base_path):
            print(f"Classifier model folder not found: {base_path}")
            return classifier_dict

        for folder in os.listdir(base_path):
            checkpoint_path = os.path.join(base_path, folder, "checkpoint.pth")
            if not os.path.exists(checkpoint_path):
                continue

            try:
                checkpoint = torch.load(checkpoint_path, map_location=self.device)

                model = smp.Unet("resnet34")
                model.fc = nn.Linear(512, 1)
                model.load_state_dict(checkpoint['model_state_dict'], strict=False)
                model.to(self.device)
                model.eval()

                classifier_dict[folder] = {
                    'model': model,
                    'epoch': checkpoint.get('epoch', 'Unknown'),
                    'file_path': checkpoint_path,
                    'timestamp': checkpoint.get('timestamp', 'N/A'),
                }

                print(f"Loaded classifier: {folder}")

            except Exception as e:
                print(f"Failed to load classifier from {folder}: {e}")

        return classifier_dict

    def create_input_panel(self):
        panel = QWidget()
        layout = QVBoxLayout()
        panel.setLayout(layout)
        
        # Title
        title = QLabel("Sky Segmentation Tool")
        title.setStyleSheet("font-size: 18px; font-weight: bold; color: #2c3e50; padding: 10px;")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        
        # Segmenter Model selection
        model_group = QGroupBox("Model Configuration")
        model_layout = QVBoxLayout()
        
        self.model_combo = QComboBox()
        self.populate_model_combo()
        model_layout.addWidget(QLabel("Select Segmenter Model:"))
        model_layout.addWidget(self.model_combo)
        
        self.model_info = QLabel("")
        self.model_info.setStyleSheet("background-color: #f8f9fa; padding: 8px; border-radius: 5px;")
        self.model_info.setWordWrap(True)
        model_layout.addWidget(self.model_info)
        
        model_group.setLayout(model_layout)
        layout.addWidget(model_group)

        enhance_group = QGroupBox("Aurora Enhancement")
        enhance_layout = QVBoxLayout()

        self.enhance_checkbox = QCheckBox("Apply Aurora Enhancement (for dark images)")
        self.enhance_checkbox.setChecked(True)
        self.enhance_checkbox.setToolTip(
            "Applies exposure, brightness, and contrast boosts for better aurora detection in dark images")
        enhance_layout.addWidget(self.enhance_checkbox)

        self.fix_mask_checkbox = QCheckBox("Fix Mask (optimize boundaries)")
        self.fix_mask_checkbox.setChecked(False)
        enhance_layout.addWidget(self.fix_mask_checkbox)

        enhance_group.setLayout(enhance_layout)
        layout.addWidget(enhance_group)

        # Drag & drop area
        drop_group = QGroupBox("Input Image")
        drop_layout = QVBoxLayout()
        
        self.drop_label = DragDropLabel(" Drag & Drop Image Here\nor click Browse below")
        drop_layout.addWidget(self.drop_label)
        
        # Browse button
        self.browse_btn = QPushButton(" Browse Image")
        self.browse_btn.setStyleSheet("""
            QPushButton {
                background-color: #007bff;
                color: white;
                border: none;
                padding: 10px;
                border-radius: 5px;
                font-size: 14px;
            }
            QPushButton:hover {
                background-color: #0056b3;
            }
            QPushButton:pressed {
                background-color: #004085;
            }
        """)
        self.browse_btn.clicked.connect(self.browse_image)
        drop_layout.addWidget(self.browse_btn)
        
        # Image info
        self.image_info = QLabel("No image loaded")
        self.image_info.setStyleSheet("background-color: #f8f9fa; padding: 8px; border-radius: 5px;")
        self.image_info.setWordWrap(True)
        drop_layout.addWidget(self.image_info)
        
        drop_group.setLayout(drop_layout)
        layout.addWidget(drop_group)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 2px solid grey;
                border-radius: 5px;
                text-align: center;
            }
            QProgressBar::chunk {
                background-color: #28a745;
                width: 20px;
            }
        """)
        layout.addWidget(self.progress_bar)
        
        # Process button
        self.process_btn = QPushButton(" Process Image")
        self.process_btn.setStyleSheet("""
            QPushButton {
                background-color: #28a745;
                color: white;
                border: none;
                padding: 12px;
                border-radius: 5px;
                font-size: 16px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #218838;
            }
            QPushButton:pressed {
                background-color: #1e7e34;
            }
            QPushButton:disabled {
                background-color: #6c757d;
            }
        """)
        self.process_btn.clicked.connect(self.process_image)
        self.process_btn.setEnabled(False)
        layout.addWidget(self.process_btn)
        
        layout.addStretch()
        
        return panel
    
    def create_output_panel(self):
        panel = QWidget()
        layout = QVBoxLayout()
        panel.setLayout(layout)
        
        # Results title
        results_title = QLabel("Results")
        results_title.setStyleSheet("font-size: 18px; font-weight: bold; color: #2c3e50; padding: 10px;")
        results_title.setAlignment(Qt.AlignCenter)
        layout.addWidget(results_title)
        
        # Results container
        results_container = QWidget()
        results_layout = QHBoxLayout()
        results_container.setLayout(results_layout)
        
        # Input image display
        input_frame = QGroupBox("Input Image")
        input_layout = QVBoxLayout()
        self.input_display = QLabel()
        self.input_display.setAlignment(Qt.AlignCenter)
        self.input_display.setStyleSheet("border: 1px solid #ddd; background-color: #f8f9fa;")
        self.input_display.setMinimumSize(400, 400)
        input_layout.addWidget(self.input_display)
        input_frame.setLayout(input_layout)
        
        # Output image display
        output_frame = QGroupBox("Sky Segmentation")
        output_layout = QVBoxLayout()
        self.output_display = QLabel()
        self.output_display.setAlignment(Qt.AlignCenter)
        self.output_display.setStyleSheet("border: 1px solid #ddd; background-color: #f8f9fa;")
        self.output_display.setMinimumSize(400, 400)
        output_layout.addWidget(self.output_display)
        output_frame.setLayout(output_layout)
        
        results_layout.addWidget(input_frame)
        results_layout.addWidget(output_frame)
        
        layout.addWidget(results_container)
        
        # Statistics
        stats_group = QGroupBox("Statistics")
        stats_layout = QHBoxLayout()
        
        self.stats_label = QLabel("Process an image to see statistics")
        self.stats_label.setStyleSheet("font-size: 14px; padding: 10px;")
        self.stats_label.setAlignment(Qt.AlignCenter)
        stats_layout.addWidget(self.stats_label)
        
        stats_group.setLayout(stats_layout)
        layout.addWidget(stats_group)
        
        return panel
    
    def populate_model_combo(self):
        """Populate model combo with best models first"""
        # Sort models by performance (you can modify this sorting)
        sorted_models = sorted(self.models_dict.items(), 
                             key=lambda x: x[1].get('epoch', 0), 
                             reverse=True)
        
        for timestamp, info in sorted_models:
            display_text = f"{timestamp} (Epoch {info['epoch']})"
            self.model_combo.addItem(display_text, timestamp)
        
        self.model_combo.currentIndexChanged.connect(self.update_model_info)
        if self.model_combo.count() > 0:
            self.update_model_info(0)
    
    def update_model_info(self, index):
        timestamp = self.model_combo.itemData(index)
        if timestamp in self.models_dict:
            info = self.models_dict[timestamp]
            text = f" Model: Epoch {info['epoch']}\n"
            text += f" Trained: {timestamp}"
            self.model_info.setText(text)
    
    def load_best_model(self):
        """Automatically select the best performing model"""
        best_timestamp = "20250712_032853"  # Your best model from evaluation
        index = self.model_combo.findData(best_timestamp)
        if index >= 0:
            self.model_combo.setCurrentIndex(index)
            self.statusBar().showMessage(f"Loaded best model: {best_timestamp}")
    
    def browse_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Select Image", "", 
            "Image Files (*.png *.jpg *.jpeg *.bmp *.tiff);;All Files (*)"
        )
        if file_path:
            self.load_image(file_path)
    
    def load_image(self, file_path):
        try:
            self.current_image_path = file_path
            
            # Load and display original image
            self.original_pixmap = QPixmap(file_path)
            if self.original_pixmap.isNull():
                raise ValueError("Could not load image")
            
            # Display scaled version
            self.display_scaled_image(self.original_pixmap, self.input_display)
            
            # Update UI
            file_info = f" {os.path.basename(file_path)}\n"
            file_info += f" {self.original_pixmap.width()} × {self.original_pixmap.height()}\n"
            file_info += f" {os.path.getsize(file_path) / 1024:.1f} KB"
            self.image_info.setText(file_info)
            
            self.process_btn.setEnabled(True)
            self.stats_label.setText("Image loaded - Click 'Process Image' to segment sky")
            self.statusBar().showMessage(f"Loaded: {os.path.basename(file_path)}")
            
            # Clear previous output
            self.output_display.clear()
            self.output_display.setText("Click 'Process Image' for segmentation")
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Could not load image:\n{str(e)}")
    
    def display_scaled_image(self, pixmap, label):
        """Display image scaled to fit label while maintaining quality"""
        if not pixmap.isNull():
            # Scale to fit while maintaining aspect ratio
            scaled_pixmap = pixmap.scaled(
                label.width() - 20, 
                label.height() - 20,
                Qt.KeepAspectRatio, 
                Qt.SmoothTransformation
            )
            label.setPixmap(scaled_pixmap)
    
    def process_image(self):
        if not self.current_image_path or self.model_combo.count() == 0:
            return
        
        timestamp = self.model_combo.currentData()
        model = self.models_dict[timestamp]['model']
        original_size = (self.original_pixmap.width(), self.original_pixmap.height())
        
        # UI updates
        self.process_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.statusBar().showMessage("Processing image...")
        
        # Run prediction
        self.prediction_thread = HighQualityPredictionThread(
            model, self.current_image_path, original_size, self.device)
        self.prediction_thread.progress.connect(self.progress_bar.setValue)
        self.prediction_thread.finished.connect(self.on_processing_finished)
        self.prediction_thread.start()
    
    def on_processing_finished(self, result):
        self.progress_bar.setVisible(False)
        self.process_btn.setEnabled(True)
        
        if 'error' in result:
            QMessageBox.critical(self, "Processing Error", result['error'])
            self.statusBar().showMessage("Processing failed")
            return
        
        self.current_prediction = result



        # Display results
        self.display_results(result)
        
        # Show success message
        sky_percentage = result['sky_ratio'] * 100
        self.statusBar().showMessage(f"Processing complete - Sky: {sky_percentage:.1f}%")
        
        # Success popup
        QMessageBox.information(
            self, 
            "Processing Complete", 
            f"Sky segmentation completed successfully!\n\n"
            f"Sky Coverage: {sky_percentage:.1f}%\n"
            f"Model: {self.model_combo.currentText()}\n"
            f"Output quality: High"
        )

    def display_results(self, result):
        # Create enhanced visualization
        original_np = np.array(result['original_image'])
        enhanced_np = np.array(result.get('enhanced_image', result['original_image']))
        mask = result['prediction_mask']

        # Create nice visualization that shows enhancement if applied
        visualization = self.create_enhanced_visualization(
            result['original_image'],
            result.get('enhanced_image', result['original_image']),
            mask
        )

        # Convert to QPixmap
        height, width, channel = visualization.shape
        bytes_per_line = 3 * width
        q_image = QImage(visualization.data, width, height, bytes_per_line, QImage.Format_RGB888)
        output_pixmap = QPixmap.fromImage(q_image)

        # Display output
        self.display_scaled_image(output_pixmap, self.output_display)

        # Update statistics with enhancement info
        sky_percentage = result['sky_ratio'] * 100
        stats_text = f" Sky Coverage: {sky_percentage:.1f}%\n"
        stats_text += f" Output Size: {width} × {height}\n"
        stats_text += f" Model: {self.model_combo.currentText()}"

        # Add enhancement info if applied
        if result.get('aurora_enhanced', False):
            stats_text += f"\n Aurora Enhancement: Applied"

        self.stats_label.setText(stats_text)
    
    def create_visualization(self, original, mask):
        """Create a visually appealing segmentation result"""
        # Create blue overlay for sky
        overlay = original.copy()
        sky_mask = (mask > 0.5)
        
        # Apply blue tint to sky regions
        overlay[sky_mask] = overlay[sky_mask] * 0.6 + np.array([30, 144, 255]) * 0.4
        
        # Add border to highlight segmentation
        border_mask = self.create_border_mask(mask)
        overlay[border_mask] = [255, 255, 0]  # Yellow border
        
        return overlay.astype(np.uint8)
    
    def create_border_mask(self, mask):
        """Create border around segmentation for better visibility"""
        kernel = np.ones((3,3), np.uint8)
        eroded = cv2.erode(mask.astype(np.uint8), kernel, iterations=1)
        dilated = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)
        border = dilated - eroded
        return border > 0
    
    def resizeEvent(self, event):
        """Handle window resize to update image displays"""
        super().resizeEvent(event)
        if self.original_pixmap:
            self.display_scaled_image(self.original_pixmap, self.input_display)
        if hasattr(self, 'current_prediction') and self.current_prediction:
            # Trigger redisplay of results
            QTimer.singleShot(100, lambda: self.display_results(self.current_prediction))

def launch_sky_segmenter(models_dict, device):
    """Launch the sky segmenter application"""
    app = QApplication(sys.argv)
    
    # Set application style
    app.setStyle('Fusion')
    
    window = SkySegmenterApp(models_dict, device)
    window.show()
    
    return app.exec_()

def load_segmentation_models_from_timestamps(timestamp_list, base_path="C:\\AuroraProject\\SkyFinder\\saved_models\\fin"):
    loaded_models = {}

    for timestamp in timestamp_list:
        try:
            folder_name = f"training_short_{timestamp}"
            checkpoint_path = os.path.join(base_path, folder_name, "checkpoint.pth")
            print(f"Attempting to load: {checkpoint_path}")

            if not os.path.exists(checkpoint_path):
                print(f"Checkpoint not found: {checkpoint_path}")
                continue

            checkpoint = torch.load(checkpoint_path, map_location=device)
            state_dict = checkpoint.get("model_state_dict", checkpoint)

            if any("encoder" in k for k in state_dict.keys()):
                model_type = "SMP"
            elif any("enc1" in k or "dec1" in k for k in state_dict.keys()):
                model_type = "TorchUNet"
            else:
                model_type = "Unknown"

            if model_type == "SMP":
                print(f"Detected SMP Unet (ResNet34) for {timestamp}")
                model = smp.Unet(
                    encoder_name="resnet34",
                    encoder_weights=None,
                    in_channels=3,
                    classes=1,
                    activation=None
                ).to(device)

            elif model_type == "TorchUNet":
                print(f"Detected custom UNet for {timestamp}")


                model = UNet().to(device)

            else:
                print(f"⚠️ Could not determine model type for {timestamp}, skipping.")
                continue

            # --- 🔧 Load weights ---
            model.load_state_dict(state_dict, strict=False)
            model.eval()

            loaded_models[timestamp] = {
                'model': model,
                'epoch': checkpoint.get('epoch', 'Unknown'),
                'loss_history': checkpoint.get('loss_history', []),
                'file_path': checkpoint_path,
                'model_type': model_type
            }

        except Exception as e:
            print(f"Failed to load model from {timestamp}: {e}")

    print(f"Loaded {len(loaded_models)} compatible models.")
    return loaded_models

def find_all_training_timestamps(base_path="C:\\AuroraProject\\SkyFinder\\saved_models\\fin"):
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

def load_all_available_models(base_path="C:\\AuroraProject\\SkyFinder\\saved_models\\fin"):
    """Load all models from all available timestamp folders"""
    timestamps = find_all_training_timestamps(base_path)
    print(f"Found {len(timestamps)} training folders: {timestamps}")
    return load_classification_models_from_timestamps(timestamps, base_path)

def load_classification_models_from_timestamps(timestamp_list, base_path="C:\\AuroraProject\\SkyFinder\\saved_models\\fin"):
    loaded_models = {}

    for timestamp in timestamp_list:
        try:
            folder_name = f"aurora_classifier_{timestamp}"
            checkpoint_path = os.path.join(base_path, folder_name, "checkpoint.pth")
            print(f"Attempting to load: {checkpoint_path}")

            if not os.path.exists(checkpoint_path):
                print(f"Checkpoint not found: {checkpoint_path}")
                continue

            checkpoint = torch.load(checkpoint_path, map_location=device)
            state_dict = checkpoint.get("model_state_dict", checkpoint)

            if any("encoder" in k for k in state_dict.keys()):
                model_type = "SMP"
            elif any("enc1" in k or "dec1" in k for k in state_dict.keys()):
                model_type = "TorchUNet"
            else:
                model_type = "Unknown"

            if model_type == "SMP":
                print(f"Detected SMP Unet (ResNet34) for {timestamp}")
                model = smp.Unet(
                    encoder_name="resnet34",
                    encoder_weights=None,
                    in_channels=3,
                    classes=1,
                    activation=None
                ).to(device)

            elif model_type == "TorchUNet":
                print(f"Detected custom UNet for {timestamp}")


                model = UNet().to(device)

            else:
                print(f"⚠️ Could not determine model type for {timestamp}, skipping.")
                continue

            # --- 🔧 Load weights ---
            model.load_state_dict(state_dict, strict=False)
            model.eval()

            loaded_models[timestamp] = {
                'model': model,
                'epoch': checkpoint.get('epoch', 'Unknown'),
                'loss_history': checkpoint.get('loss_history', []),
                'file_path': checkpoint_path,
                'model_type': model_type
            }

        except Exception as e:
            print(f"Failed to load model from {timestamp}: {e}")

    print(f"Loaded {len(loaded_models)} compatible models.")
    return loaded_models

# Usage
if __name__ == '__main__':
    # Load your models
    models_dict = load_all_available_models()
    
    # Launch the application
    sys.exit(launch_sky_segmenter(models_dict, device))