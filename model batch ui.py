import sys
import os
from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, 
                             QPushButton, QLabel, QFileDialog, QComboBox, 
                             QWidget, QProgressBar, QMessageBox, QSplitter,
                             QGroupBox, QFrame, QTabWidget, QListWidget, 
                             QListWidgetItem, QScrollArea, QGridLayout,
                             QCheckBox, QLineEdit, QToolBar, QAction, QToolButton)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QTimer, QSize
from PyQt5.QtGui import QPixmap, QImage, QDragEnterEvent, QDropEvent, QIcon, QFont
import numpy as np
from PIL import Image
import cv2
import shutil
from datetime import datetime

class BatchPredictionThread(QThread):
    """Thread for batch processing multiple images"""
    progress = pyqtSignal(int, str)  # progress percentage, current file
    finished = pyqtSignal(dict)      # results summary
    file_processed = pyqtSignal(dict)  # individual file result
    
    def __init__(self, model, input_folder, output_folder, process_method, device):
        super().__init__()
        self.model = model
        self.input_folder = input_folder
        self.output_folder = output_folder
        self.process_method = process_method
        self.device = device
        self.canceled = False
    
    def run(self):
        try:
            # Get all image files
            image_files = []
            for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']:
                image_files.extend(self.find_files(self.input_folder, ext))
            
            total_files = len(image_files)
            if total_files == 0:
                self.finished.emit({'error': 'No image files found in selected folder'})
                return
            
            results = []
            os.makedirs(self.output_folder, exist_ok=True)
            
            for i, image_file in enumerate(image_files):
                if self.canceled:
                    break
                
                self.progress.emit(int((i / total_files) * 100), os.path.basename(image_file))
                
                try:
                    result = self.process_single_image(image_file, i)
                    results.append(result)
                    self.file_processed.emit(result)
                    
                except Exception as e:
                    error_result = {
                        'input_path': image_file,
                        'success': False,
                        'error': str(e),
                        'filename': os.path.basename(image_file)
                    }
                    results.append(error_result)
                    self.file_processed.emit(error_result)
            
            # Summary
            successful = [r for r in results if r.get('success', False)]
            failed = [r for r in results if not r.get('success', False)]
            
            self.finished.emit({
                'success': True,
                'total_processed': len(results),
                'successful': len(successful),
                'failed': len(failed),
                'output_folder': self.output_folder,
                'results': results
            })
            
        except Exception as e:
            self.finished.emit({'error': str(e)})
    
    def find_files(self, folder, pattern):
        """Recursively find files matching pattern"""
        matches = []
        for root, dirs, files in os.walk(folder):
            for file in files:
                if file.lower().endswith(pattern[1:]):
                    matches.append(os.path.join(root, file))
        return matches
    
    def process_single_image(self, image_path, index):
        """Process a single image with the selected method"""
        if self.process_method == "demo":
            return self.mock_predict_sky(image_path, index)
        else:
            # For real model prediction (when PyTorch is fixed)
            return self.mock_predict_sky(image_path, index)  # Placeholder
    
    def mock_predict_sky(self, image_path, index):
        """Mock sky segmentation for demo"""
        # Load image
        image = Image.open(image_path).convert("RGB")
        original_size = image.size
        
        # Convert to numpy
        img_np = np.array(image)
        
        # Simple mock segmentation
        hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV)
        lower_blue = np.array([100, 50, 50])
        upper_blue = np.array([140, 255, 255])
        mask = cv2.inRange(hsv, lower_blue, upper_blue)
        mask = mask.astype(np.float32) / 255.0
        
        noise = np.random.random(mask.shape) * 0.3
        mask = np.clip(mask + noise, 0, 1)
        sky_ratio = np.mean(mask)
        
        # Create output visualization
        visualization = self.create_visualization(img_np, mask)
        output_image = Image.fromarray(visualization)
        
        # Save output
        filename = os.path.basename(image_path)
        name, ext = os.path.splitext(filename)
        output_filename = f"{name}_segmented{ext}"
        output_path = os.path.join(self.output_folder, output_filename)
        output_image.save(output_path)
        
        return {
            'input_path': image_path,
            'output_path': output_path,
            'sky_ratio': sky_ratio,
            'success': True,
            'filename': filename,
            'index': index
        }
    
    def create_visualization(self, original, mask):
        """Create visualization with blue sky overlay"""
        overlay = original.copy()
        sky_mask = (mask > 0.5)
        overlay[sky_mask] = overlay[sky_mask] * 0.6 + np.array([30, 144, 255]) * 0.4
        return overlay.astype(np.uint8)
    
    def cancel(self):
        self.canceled = True

class EnhancedSkySegmenterApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.current_image_path = None
        self.current_prediction = None
        self.original_pixmap = None
        self.batch_thread = None
        self.batch_results = []
        
        self.init_ui()
        
    def init_ui(self):
        self.setWindowTitle("Sky Segmenter - Single & Batch Processing")
        self.setGeometry(100, 100, 1400, 800)
        
        # Central widget with tabs
        self.tab_widget = QTabWidget()
        self.setCentralWidget(self.tab_widget)
        
        # Create tabs
        self.single_tab = self.create_single_tab()
        self.batch_tab = self.create_batch_tab()
        self.results_tab = self.create_results_tab()
        
        self.tab_widget.addTab(self.single_tab, "🖼️ Single Image")
        self.tab_widget.addTab(self.batch_tab, "📁 Batch Processing")
        self.tab_widget.addTab(self.results_tab, "📊 Results")
        
        # Status bar
        self.statusBar().showMessage("Ready - Select a tab to start")
    
    def create_single_tab(self):
        """Create the single image processing tab"""
        tab = QWidget()
        layout = QHBoxLayout()
        tab.setLayout(layout)
        
        # Left panel - Controls
        left_panel = self.create_single_controls()
        left_panel.setMaximumWidth(400)
        
        # Right panel - Display
        right_panel = self.create_single_display()
        
        layout.addWidget(left_panel)
        layout.addWidget(right_panel)
        
        return tab
    
    def create_single_controls(self):
        panel = QWidget()
        layout = QVBoxLayout()
        panel.setLayout(layout)
        
        # Title
        title = QLabel("Single Image Processing")
        title.setStyleSheet("font-size: 18px; font-weight: bold; color: #2c3e50; padding: 10px;")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        
        # Drag & drop area
        drop_group = QGroupBox("Input Image")
        drop_layout = QVBoxLayout()
        
        self.drop_label = DragDropLabel("📁 Drag & Drop Image Here\nor click Browse below")
        drop_layout.addWidget(self.drop_label)
        
        self.browse_btn = QPushButton("📂 Browse Image")
        self.browse_btn.setStyleSheet(self.get_button_style())
        self.browse_btn.clicked.connect(self.browse_image)
        drop_layout.addWidget(self.browse_btn)
        
        self.image_info = QLabel("No image loaded")
        self.image_info.setStyleSheet("background-color: #f8f9fa; padding: 8px; border-radius: 5px;")
        self.image_info.setWordWrap(True)
        drop_layout.addWidget(self.image_info)
        
        drop_group.setLayout(drop_layout)
        layout.addWidget(drop_group)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        
        # Process button
        self.process_btn = QPushButton("🚀 Process Image")
        self.process_btn.setStyleSheet(self.get_process_button_style())
        self.process_btn.clicked.connect(self.process_single_image)
        self.process_btn.setEnabled(False)
        layout.addWidget(self.process_btn)
        
        layout.addStretch()
        
        return panel
    
    def create_single_display(self):
        panel = QWidget()
        layout = QVBoxLayout()
        panel.setLayout(layout)
        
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
        self.input_display.setText("Input image will appear here")
        input_layout.addWidget(self.input_display)
        input_frame.setLayout(input_layout)
        
        # Output image display
        output_frame = QGroupBox("Sky Segmentation")
        output_layout = QVBoxLayout()
        self.output_display = QLabel()
        self.output_display.setAlignment(Qt.AlignCenter)
        self.output_display.setStyleSheet("border: 1px solid #ddd; background-color: #f8f9fa;")
        self.output_display.setMinimumSize(400, 400)
        self.output_display.setText("Segmentation result will appear here")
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
    
    def create_batch_tab(self):
        """Create the batch processing tab"""
        tab = QWidget()
        layout = QVBoxLayout()
        tab.setLayout(layout)
        
        # Title
        title = QLabel("Batch Image Processing")
        title.setStyleSheet("font-size: 18px; font-weight: bold; color: #2c3e50; padding: 10px;")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        
        # Configuration section
        config_group = QGroupBox("Batch Configuration")
        config_layout = QGridLayout()
        
        # Input folder
        config_layout.addWidget(QLabel("Input Folder:"), 0, 0)
        self.input_folder_edit = QLineEdit()
        self.input_folder_edit.setPlaceholderText("Select folder containing images...")
        config_layout.addWidget(self.input_folder_edit, 0, 1)
        
        self.input_folder_btn = QPushButton("Browse...")
        self.input_folder_btn.clicked.connect(self.browse_input_folder)
        config_layout.addWidget(self.input_folder_btn, 0, 2)
        
        # Output folder
        config_layout.addWidget(QLabel("Output Folder:"), 1, 0)
        self.output_folder_edit = QLineEdit()
        self.output_folder_edit.setPlaceholderText("Select folder for processed images...")
        config_layout.addWidget(self.output_folder_edit, 1, 1)
        
        self.output_folder_btn = QPushButton("Browse...")
        self.output_folder_btn.clicked.connect(self.browse_output_folder)
        config_layout.addWidget(self.output_folder_btn, 1, 2)
        
        # Process method
        config_layout.addWidget(QLabel("Processing Method:"), 2, 0)
        self.method_combo = QComboBox()
        self.method_combo.addItems(["Demo Color-Based", "AI Model (when available)"])
        config_layout.addWidget(self.method_combo, 2, 1)
        
        config_group.setLayout(config_layout)
        layout.addWidget(config_group)
        
        # Progress section
        progress_group = QGroupBox("Batch Progress")
        progress_layout = QVBoxLayout()
        
        self.batch_progress_bar = QProgressBar()
        self.batch_progress_bar.setVisible(False)
        progress_layout.addWidget(self.batch_progress_bar)
        
        self.current_file_label = QLabel("Ready to start batch processing")
        self.current_file_label.setStyleSheet("font-style: italic; color: #666;")
        progress_layout.addWidget(self.current_file_label)
        
        # File count
        self.file_count_label = QLabel("No folder selected")
        progress_layout.addWidget(self.file_count_label)
        
        progress_group.setLayout(progress_layout)
        layout.addWidget(progress_group)
        
        # Control buttons
        button_layout = QHBoxLayout()
        
        self.start_batch_btn = QPushButton("🚀 Start Batch Processing")
        self.start_batch_btn.setStyleSheet(self.get_process_button_style())
        self.start_batch_btn.clicked.connect(self.start_batch_processing)
        self.start_batch_btn.setEnabled(False)
        button_layout.addWidget(self.start_batch_btn)
        
        self.cancel_batch_btn = QPushButton("❌ Cancel")
        self.cancel_batch_btn.setStyleSheet("""
            QPushButton {
                background-color: #dc3545;
                color: white;
                border: none;
                padding: 10px;
                border-radius: 5px;
                font-size: 14px;
            }
            QPushButton:hover { background-color: #c82333; }
            QPushButton:disabled { background-color: #6c757d; }
        """)
        self.cancel_batch_btn.clicked.connect(self.cancel_batch_processing)
        self.cancel_batch_btn.setEnabled(False)
        button_layout.addWidget(self.cancel_batch_btn)
        
        layout.addLayout(button_layout)
        
        # Quick actions
        quick_group = QGroupBox("Quick Actions")
        quick_layout = QHBoxLayout()
        
        self.open_output_btn = QPushButton("📂 Open Output Folder")
        self.open_output_btn.clicked.connect(self.open_output_folder)
        self.open_output_btn.setEnabled(False)
        quick_layout.addWidget(self.open_output_btn)
        
        self.view_results_btn = QPushButton("📊 View Results")
        self.view_results_btn.clicked.connect(lambda: self.tab_widget.setCurrentIndex(2))
        quick_layout.addWidget(self.view_results_btn)
        
        quick_group.setLayout(quick_layout)
        layout.addWidget(quick_group)
        
        layout.addStretch()
        
        return tab
    
    def create_results_tab(self):
        """Create the results viewing tab"""
        tab = QWidget()
        layout = QVBoxLayout()
        tab.setLayout(layout)
        
        # Title
        title = QLabel("Batch Processing Results")
        title.setStyleSheet("font-size: 18px; font-weight: bold; color: #2c3e50; padding: 10px;")
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        
        # Summary section
        summary_group = QGroupBox("Processing Summary")
        summary_layout = QVBoxLayout()
        
        self.summary_label = QLabel("No batch processing completed yet")
        self.summary_label.setStyleSheet("font-size: 14px; padding: 10px;")
        summary_layout.addWidget(self.summary_label)
        
        summary_group.setLayout(summary_layout)
        layout.addWidget(summary_group)
        
        # Results list
        results_group = QGroupBox("Processed Files")
        results_layout = QVBoxLayout()
        
        self.results_list = QListWidget()
        self.results_list.itemClicked.connect(self.on_result_selected)
        results_layout.addWidget(self.results_list)
        
        results_group.setLayout(results_layout)
        layout.addWidget(results_group)
        
        # Preview area
        preview_group = QGroupBox("Image Preview")
        preview_layout = QHBoxLayout()
        
        self.preview_original = QLabel()
        self.preview_original.setAlignment(Qt.AlignCenter)
        self.preview_original.setStyleSheet("border: 1px solid #ddd; background-color: #f8f9fa;")
        self.preview_original.setMinimumSize(300, 300)
        self.preview_original.setText("Select a file to preview")
        preview_layout.addWidget(self.preview_original)
        
        self.preview_processed = QLabel()
        self.preview_processed.setAlignment(Qt.AlignCenter)
        self.preview_processed.setStyleSheet("border: 1px solid #ddd; background-color: #f8f9fa;")
        self.preview_processed.setMinimumSize(300, 300)
        self.preview_processed.setText("Processed version will appear here")
        preview_layout.addWidget(self.preview_processed)
        
        preview_group.setLayout(preview_layout)
        layout.addWidget(preview_group)
        
        return tab
    
    # ... (Previous methods for single image processing remain mostly the same)
    
    def browse_input_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Input Folder")
        if folder:
            self.input_folder_edit.setText(folder)
            self.update_file_count()
            self.start_batch_btn.setEnabled(True)
    
    def browse_output_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Output Folder")
        if folder:
            self.output_folder_edit.setText(folder)
    
    def update_file_count(self):
        folder = self.input_folder_edit.text()
        if folder and os.path.exists(folder):
            count = len([f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
            self.file_count_label.setText(f"Found {count} image files")
        else:
            self.file_count_label.setText("No folder selected")
    
    def start_batch_processing(self):
        input_folder = self.input_folder_edit.text()
        output_folder = self.output_folder_edit.text()
        
        if not input_folder or not os.path.exists(input_folder):
            QMessageBox.warning(self, "Error", "Please select a valid input folder")
            return
        
        if not output_folder:
            # Create default output folder
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_folder = os.path.join(os.path.dirname(input_folder), f"sky_segmentation_{timestamp}")
            self.output_folder_edit.setText(output_folder)
        
        # Start batch processing
        self.batch_progress_bar.setVisible(True)
        self.batch_progress_bar.setValue(0)
        self.start_batch_btn.setEnabled(False)
        self.cancel_batch_btn.setEnabled(True)
        self.current_file_label.setText("Starting batch processing...")
        
        # Clear previous results
        self.batch_results = []
        self.results_list.clear()
        
        # Start batch thread
        self.batch_thread = BatchPredictionThread(
            model=None,  # Placeholder for real model
            input_folder=input_folder,
            output_folder=output_folder,
            process_method="demo",
            device="cpu"
        )
        self.batch_thread.progress.connect(self.on_batch_progress)
        self.batch_thread.file_processed.connect(self.on_file_processed)
        self.batch_thread.finished.connect(self.on_batch_finished)
        self.batch_thread.start()
    
    def on_batch_progress(self, progress, filename):
        self.batch_progress_bar.setValue(progress)
        self.current_file_label.setText(f"Processing: {filename}")
    
    def on_file_processed(self, result):
        self.batch_results.append(result)
        
        # Add to results list
        if result['success']:
            item_text = f"✅ {result['filename']} - Sky: {result['sky_ratio']*100:.1f}%"
            item = QListWidgetItem(item_text)
            item.setData(Qt.UserRole, result)
        else:
            item_text = f"❌ {result['filename']} - Error: {result['error']}"
            item = QListWidgetItem(item_text)
            item.setForeground(Qt.red)
        
        self.results_list.addItem(item)
    
    def on_batch_finished(self, summary):
        self.batch_progress_bar.setVisible(False)
        self.start_batch_btn.setEnabled(True)
        self.cancel_batch_btn.setEnabled(False)
        self.open_output_btn.setEnabled(True)
        
        if 'error' in summary:
            QMessageBox.critical(self, "Batch Processing Error", summary['error'])
            self.current_file_label.setText("Batch processing failed")
            return
        
        # Show summary
        success_rate = (summary['successful'] / summary['total_processed']) * 100
        summary_text = f"""
        Batch Processing Complete!
        
        📊 Summary:
        • Total processed: {summary['total_processed']}
        • Successful: {summary['successful']}
        • Failed: {summary['failed']}
        • Success rate: {success_rate:.1f}%
        • Output folder: {summary['output_folder']}
        """
        
        self.summary_label.setText(summary_text)
        self.current_file_label.setText(f"Completed: {summary['successful']}/{summary['total_processed']} successful")
        
        # Switch to results tab
        self.tab_widget.setCurrentIndex(2)
        
        QMessageBox.information(self, "Batch Complete", 
                              f"Processed {summary['total_processed']} images\n"
                              f"Success rate: {success_rate:.1f}%")
    
    def cancel_batch_processing(self):
        if self.batch_thread and self.batch_thread.isRunning():
            self.batch_thread.cancel()
            self.batch_thread.wait()
        
        self.batch_progress_bar.setVisible(False)
        self.start_batch_btn.setEnabled(True)
        self.cancel_batch_btn.setEnabled(False)
        self.current_file_label.setText("Batch processing canceled")
    
    def on_result_selected(self, item):
        """Show preview of selected result"""
        result = item.data(Qt.UserRole)
        if result and result['success']:
            # Show original image
            original_pixmap = QPixmap(result['input_path'])
            if not original_pixmap.isNull():
                self.preview_original.setPixmap(
                    original_pixmap.scaled(300, 300, Qt.KeepAspectRatio, Qt.SmoothTransformation))
            
            # Show processed image
            processed_pixmap = QPixmap(result['output_path'])
            if not processed_pixmap.isNull():
                self.preview_processed.setPixmap(
                    processed_pixmap.scaled(300, 300, Qt.KeepAspectRatio, Qt.SmoothTransformation))
    
    def open_output_folder(self):
        output_folder = self.output_folder_edit.text()
        if output_folder and os.path.exists(output_folder):
            os.startfile(output_folder)  # Windows
        # For other OS: subprocess.run(['open', output_folder])  # Mac
        # For other OS: subprocess.run(['xdg-open', output_folder])  # Linux
    
    def get_button_style(self):
        return """
            QPushButton {
                background-color: #007bff;
                color: white;
                border: none;
                padding: 10px;
                border-radius: 5px;
                font-size: 14px;
            }
            QPushButton:hover { background-color: #0056b3; }
            QPushButton:pressed { background-color: #004085; }
        """
    
    def get_process_button_style(self):
        return """
            QPushButton {
                background-color: #28a745;
                color: white;
                border: none;
                padding: 12px;
                border-radius: 5px;
                font-size: 16px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #218838; }
            QPushButton:pressed { background-color: #1e7e34; }
            QPushButton:disabled { background-color: #6c757d; }
        """

# Include the DragDropLabel class from previous code here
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


def launch_enhanced_segmenter():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = EnhancedSkySegmenterApp()
    window.show()
    return app.exec_()

def load_models_from_timestamps(timestamp_list, base_path="C:\\AuroraProject\\SkyFinder\\saved_models"):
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
            model = UNet().to(device)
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


if __name__ == '__main__':
    sys.exit(launch_enhanced_segmenter())