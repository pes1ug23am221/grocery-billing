import torch
import cv2
import numpy as np
import os
from pathlib import Path
import yaml
from PIL import Image
import torchvision.transforms as transforms
from ultralytics import YOLO
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import easyocr
import re
from multiprocessing import freeze_support
import glob  # For listing .pth files in fewshot dir
import torch.nn as nn  # For SVDDNet

# Load the data.yaml configuration
with open('data.yaml', 'r') as file:
    data_config = yaml.safe_load(file)

# Get class names from the config
class_names = {int(k): v for k, v in data_config['names'].items()}
num_classes = data_config['nc']

print(f"Processing {num_classes} classes: {list(class_names.values())}")

# Define image transformations for classifier
classifier_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Few-shot SVDD Model Class (from occ.py)
class SVDDNet(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()
        from torchvision import models
        self.backbone = models.efficientnet_b0(pretrained=True)
        self.backbone.classifier = nn.Identity()  # Extract 1280-dim features
        # Freeze early layers for few-shot
        for param in self.backbone.features[:4].parameters():
            param.requires_grad = False
        self.fc = nn.Linear(1280, latent_dim)
        self.center = nn.Parameter(torch.zeros(1, latent_dim))
    
    def forward(self, x):
        feats = self.backbone(x)
        z = self.fc(feats)
        dist = torch.sum((z - self.center) ** 2, dim=1)
        return dist, z

# Few-shot Prediction Function (adapted for cropped numpy images)
def predict_fewshot(cropped_image, model_path, threshold):
    """Predict if cropped image matches the one-class model"""
    from torchvision import transforms
    ckpt = torch.load(model_path, map_location='cpu')
    net = SVDDNet()
    net.load_state_dict(ckpt['model_state'])
    net.center.data = ckpt['center']
    net.eval()
    
    transform_single = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Convert cropped numpy (RGB) to PIL
    pil_img = Image.fromarray(cropped_image)
    tensor = transform_single(pil_img).unsqueeze(0)
    
    with torch.no_grad():
        dist, _ = net(tensor)
        is_match = dist.item() < threshold
        if is_match:
            conf = 1 - (dist.item() / threshold)
        else:
            conf = np.exp(- (dist.item() - threshold) / threshold)
        conf = max(0, min(1, conf))
        return is_match, conf

class OCRProcessor:
    def __init__(self):
        print("🚀 Initializing EasyOCR...")
        # Initialize EasyOCR reader (English language)
        self.reader = easyocr.Reader(['en'])
        print("✅ EasyOCR Loaded")
        
        # Create search patterns for each class
        self.patterns = {}
        for class_id, class_name in class_names.items():
            pattern = class_name.lower().replace('-', ' ').replace('_', ' ')
            self.patterns[class_name] = re.compile(r'\b' + re.escape(pattern) + r'\b', re.IGNORECASE)
        
        print(f"🎯 OCR configured for {len(self.patterns)} classes")
    
    def extract_text_from_object(self, object_image):
        """Extract text from isolated object image using EasyOCR"""
        if object_image.size == 0:
            return "", 0.0
        
        try:
            # Use EasyOCR to detect text
            results = self.reader.readtext(object_image)
            
            if not results:
                return "", 0.0
            
            # Combine all detected text
            all_text = " ".join([result[1] for result in results])
            confidence = np.mean([result[2] for result in results]) if results else 0.0
            
            return all_text.strip(), confidence
            
        except Exception as e:
            print(f"OCR Error: {e}")
            return "", 0.0
    
    def match_text_to_class(self, text):
        """Match extracted text to class names"""
        if not text or len(text) < 2:
            return None, 0.0
        
        text_lower = text.lower()
        best_class = None
        best_confidence = 0.0
        
        for class_name, pattern in self.patterns.items():
            confidence = 0.0
            class_name_clean = class_name.lower().replace('-', ' ').replace('_', ' ')
            
            # Exact pattern match
            if pattern.search(text_lower):
                confidence = 0.95
            # Contains class name
            elif class_name_clean in text_lower:
                confidence = 0.85
            # Brand name match (first word)
            elif class_name_clean.split()[0] in text_lower:
                confidence = 0.70
            # Partial word matching
            else:
                class_words = set(class_name_clean.split())
                text_words = set(text_lower.split())
                common_words = class_words.intersection(text_words)
                
                if common_words:
                    confidence = 0.4 + (len(common_words) / len(class_words)) * 0.4
        
            if confidence > best_confidence:
                best_confidence = confidence
                best_class = class_name
        
        return best_class, best_confidence

def load_classifier_model(model_path, num_classes):
    """Load the EfficientNet-B0 classifier model"""
    from torchvision.models import efficientnet_b0
    import torch.nn as nn
    
    model = efficientnet_b0()
    model.classifier = nn.Sequential(
        nn.Dropout(0.2), 
        nn.Linear(model.classifier[1].in_features, num_classes)
    )
    
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint)
    model.eval()
    
    return model

def load_yolo_model(model_path):
    """Load YOLO model"""
    model = YOLO(model_path)
    return model

def predict_classifier(model, image, transform):
    """Make prediction using classifier model on PIL Image"""
    try:
        if isinstance(image, np.ndarray):
            image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        
        image_tensor = transform(image).unsqueeze(0)
        
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        return predicted.item(), confidence.item()
    except Exception as e:
        print(f"Classifier error: {e}")
        return -1, 0.0

def detect_and_crop_objects(yolo_model, image_path, confidence_threshold=0.25):
    """Detect objects using YOLO and return cropped regions"""
    results = yolo_model(image_path, conf=confidence_threshold, verbose=False)
    
    if len(results) == 0 or results[0].boxes is None:
        return [], None
    
    # Get the original image
    original_image = cv2.imread(image_path)
    original_image_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
    
    detections = []
    boxes = results[0].boxes
    
    for i, box in enumerate(boxes):
        # Get bounding box coordinates
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        confidence = float(box.conf[0])
        class_id = int(box.cls[0])
        class_name = class_names.get(class_id, "Unknown")
        
        # Convert to integers
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        
        # Crop the object from original image
        cropped_object = original_image_rgb[y1:y2, x1:x2]
        
        # Add padding to ensure minimum size
        h, w = cropped_object.shape[:2]
        if h < 50 or w < 50:
            # Skip very small detections
            continue
        
        detection_info = {
            'bbox': (x1, y1, x2, y2),
            'confidence': confidence,
            'class_id': class_id,
            'class_name': class_name,
            'cropped_image': cropped_object,
            'detection_id': i
        }
        
        detections.append(detection_info)
    
    return detections, original_image_rgb

def classify_objects(classifier_model, ocr_processor, detections):
    """Classify cropped objects using classifier model AND OCR, with few-shot fallback"""
    classified_objects = []
    
    # Load few-shot models from models/fewshot/
    fewshot_dir = Path('models/fewshot')
    fewshot_models = {}
    if fewshot_dir.exists():
        for pth_file in fewshot_dir.glob('*.pth'):
            class_name = pth_file.stem  # e.g., 'bingo' from 'bingo.pth'
            ckpt = torch.load(pth_file, map_location='cpu')
            thresh = ckpt['threshold']
            fewshot_models[class_name] = thresh  # Store thresh; load net on-demand
        print(f"✅ Loaded {len(fewshot_models)} few-shot models")
    else:
        print("⚠️  Few-shot dir 'models/fewshot/' not found—skipping fallback")
        fewshot_models = {}
    
    FEWSHOT_CONF_THRESH = 0.7  # High conf for few-shot match
    FALLBACK_THRESH = 0.5      # Trigger few-shot if classifier/OCR < 0.5
    
    for detection in detections:
        cropped_image = detection['cropped_image']
        
        # Convert numpy array to PIL Image for classifier
        pil_image = Image.fromarray(cropped_image)
        
        # Get classifier prediction
        classifier_class, classifier_conf = predict_classifier(
            classifier_model, pil_image, classifier_transform
        )
        classifier_class_name = class_names.get(classifier_class, "Unknown")
        
        # Get OCR text extraction and matching
        ocr_text, ocr_confidence = ocr_processor.extract_text_from_object(cropped_image)
        ocr_matched_class, ocr_match_confidence = ocr_processor.match_text_to_class(ocr_text)
        
        # Few-shot fallback if both low conf
        fewshot_class = None
        fewshot_conf = 0.0
        if classifier_conf < FALLBACK_THRESH and (ocr_match_confidence < FALLBACK_THRESH or ocr_matched_class is None):
            print(f"🔄 Few-shot fallback for object {detection['detection_id']}")
            best_fewshot_conf = 0.0
            for class_name, thresh in fewshot_models.items():
                is_match, conf = predict_fewshot(cropped_image, f"models/fewshot/{class_name}.pth", thresh)
                if is_match and conf > best_fewshot_conf:
                    best_fewshot_conf = conf
                    fewshot_class = class_name
            if best_fewshot_conf > FEWSHOT_CONF_THRESH:
                fewshot_conf = best_fewshot_conf
                print(f"  🎯 Few-shot match: {fewshot_class} ({fewshot_conf:.2f})")
        
        # Combine detection and classification info
        object_info = {
            **detection,
            'classifier_class_id': classifier_class,
            'classifier_class_name': classifier_class_name,
            'classifier_confidence': classifier_conf,
            'classification_match': detection['class_id'] == classifier_class,
            'ocr_text': ocr_text,
            'ocr_confidence': ocr_confidence,
            'ocr_matched_class': ocr_matched_class,
            'ocr_match_confidence': ocr_match_confidence,
            'ocr_classifier_match': classifier_class_name == ocr_matched_class if ocr_matched_class else False,
            # Few-shot info
            'fewshot_class': fewshot_class,
            'fewshot_confidence': fewshot_conf,
            'final_class': fewshot_class if fewshot_class else classifier_class_name,  # Override if few-shot wins
            'final_confidence': max(classifier_conf, ocr_match_confidence, fewshot_conf) if fewshot_class else max(classifier_conf, ocr_match_confidence)
        }
        
        classified_objects.append(object_info)
    
    return classified_objects

def create_detection_visualization(original_image, classified_objects, output_path=None):
    """Create visualization of detection results with OCR and few-shot info"""
    fig, ax = plt.subplots(1, 1, figsize=(15, 10))
    ax.imshow(original_image)
    ax.set_title('YOLO Object Detection with Classification & OCR + Few-Shot Results', fontsize=16, fontweight='bold')
    ax.axis('off')
    
    # Draw bounding boxes on original image
    for obj in classified_objects:
        x1, y1, x2, y2 = obj['bbox']
        
        # Choose color based on final match (incl. few-shot)
        final_match = obj['final_class'] == obj['class_name'] or obj['fewshot_class'] == obj['class_name']
        color = 'green' if final_match else 'red'
        
        # Draw bounding box
        rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, 
                               linewidth=3, edgecolor=color, facecolor='none')
        ax.add_patch(rect)
        
        # Enhanced label with all confidences
        label_lines = [
            f"YOLO: {obj['class_name']} ({obj['confidence']:.2f})",
            f"Final: {obj['final_class']} ({obj['final_confidence']:.2f})"
        ]
        
        # Add classifier info
        label_lines.append(f"Cls: {obj['classifier_class_name']} ({obj['classifier_confidence']:.2f})")
        
        # Add OCR information if available
        if obj['ocr_text']:
            label_lines.append(f"OCR Text: '{obj['ocr_text']}' (det: {obj['ocr_confidence']:.2f})")
            if obj['ocr_matched_class']:
                label_lines.append(f"OCR Match: {obj['ocr_matched_class']} ({obj['ocr_match_confidence']:.2f})")
        
        # Add few-shot info (always show conf, even if 0.0)
        label_lines.append(f"Few-Shot: {obj['fewshot_class'] or 'None'} ({obj['fewshot_confidence']:.2f})")
        
        label = "\n".join(label_lines)
        
        ax.text(x1, y1-10, label, fontsize=8, color=color, weight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.9))
    
    plt.tight_layout()
    if output_path:
        plt.savefig(f"{output_path}_detection_results.png", dpi=300, bbox_inches='tight')
        print(f"  📄 Saved: {Path(output_path).name}_detection_results.png")
    plt.show()
    plt.close()

def create_object_grid_visualization(classified_objects, output_path=None):
    """Create grid visualization of classified objects with OCR and few-shot info"""
    num_objects = len(classified_objects)
    if num_objects == 0:
        return
    
    # Calculate grid size
    cols = min(3, num_objects)
    rows = (num_objects + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    fig.suptitle('Individual Object Classification & OCR + Few-Shot Results', fontsize=16, fontweight='bold')
    
    # Handle different subplot configurations
    if rows == 1 and cols == 1:
        axes = [axes]
    elif rows == 1:
        axes = axes
    elif cols == 1:
        axes = axes
    else:
        axes = axes.flatten()
    
    for idx, obj in enumerate(classified_objects):
        if idx < len(axes):
            # Display cropped object
            axes[idx].imshow(obj['cropped_image'])
            
            # Enhanced title with all confidences
            final_match = obj['final_class'] == obj['class_name'] or obj['fewshot_class'] == obj['class_name']
            match_status = "✓ MATCH" if final_match else "✗ MISMATCH"
            color = "green" if final_match else "red"
            
            title_lines = [
                f"Object {idx+1}",
                f"YOLO: {obj['class_name']} ({obj['confidence']:.2f})",
                f"Final: {obj['final_class']} ({obj['final_confidence']:.2f})",
                f"{match_status}"
            ]
            
            # Add classifier info
            title_lines.append(f"Cls: {obj['classifier_class_name']} ({obj['classifier_confidence']:.2f})")
            
            # Add OCR information if available
            if obj['ocr_text']:
                title_lines.append(f"OCR Text: '{obj['ocr_text'][:20]}{'...' if len(obj['ocr_text']) > 20 else ''}' (det: {obj['ocr_confidence']:.2f})")
                if obj['ocr_matched_class']:
                    title_lines.append(f"OCR Match: {obj['ocr_matched_class']} ({obj['ocr_match_confidence']:.2f})")
            else:
                title_lines.append(f"OCR: No text (det: {obj['ocr_confidence']:.2f})")
            
            # Add few-shot info (always show conf, even if 0.0)
            title_lines.append(f"Few-Shot: {obj['fewshot_class'] or 'None'} ({obj['fewshot_confidence']:.2f})")
            
            title = "\n".join(title_lines)
            
            axes[idx].set_title(title, fontsize=10, weight='bold', color=color)
            axes[idx].axis('off')
    
    # Hide empty subplots
    for idx in range(num_objects, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    if output_path:
        plt.savefig(f"{output_path}_classified_objects.png", dpi=300, bbox_inches='tight')
        print(f"  📄 Saved: {Path(output_path).name}_classified_objects.png")
    plt.show()
    plt.close()

def process_single_image(image_path, yolo_model, classifier_model, ocr_processor, output_dir="pipeline_results"):
    """Process a single image through the complete pipeline"""
    print(f"\n{'='*60}")
    print(f"PROCESSING: {Path(image_path).name}")
    print(f"{'='*60}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    image_stem = Path(image_path).stem
    output_path = os.path.join(output_dir, image_stem)
    
    # Step 1: YOLO Object Detection
    print("🔍 Step 1: YOLO Object Detection...")
    detections, original_image = detect_and_crop_objects(yolo_model, image_path)
    
    if not detections:
        print("❌ No objects detected!")
        return None
    
    print(f"✅ Detected {len(detections)} objects")
    
    # Display YOLO detection results
    print("\n📦 YOLO DETECTION RESULTS:")
    print("-" * 50)
    for i, det in enumerate(detections):
        print(f"Object {i+1}: {det['class_name']} (conf: {det['confidence']:.3f}) "
              f"at {det['bbox']}")
    
    # Step 2: Classifier + OCR + Few-Shot Object Processing
    print("\n🎯 Step 2: Classifier & OCR + Few-Shot Object Processing...")
    classified_objects = classify_objects(classifier_model, ocr_processor, detections)
    
    print(f"✅ Processed {len(classified_objects)} objects with classifier + OCR + few-shot")
    
    # Display enhanced classification results with all confidences
    print("\n🎓 CLASSIFICATION & OCR + FEW-SHOT RESULTS:")
    print("-" * 50)
    for i, obj in enumerate(classified_objects):
        final_match = obj['final_class'] == obj['class_name'] or obj['fewshot_class'] == obj['class_name']
        match_status = "MATCH ✓" if final_match else "MISMATCH ✗"
        status_color = "🟢" if final_match else "🔴"
        print(f"{status_color} Object {i+1}:")
        print(f"  YOLO: {obj['class_name']} (conf: {obj['confidence']:.3f})")
        print(f"  Final: {obj['final_class']} (conf: {obj['final_confidence']:.3f})")
        print(f"  Status: {match_status}")
        
        # Display classifier info
        print(f"  Cls: {obj['classifier_class_name']} (conf: {obj['classifier_confidence']:.3f})")
        
        # Display OCR results
        if obj['ocr_text']:
            ocr_match_status = "🟢" if obj['ocr_classifier_match'] else "🟡"
            print(f"  📝 OCR Text: '{obj['ocr_text']}' (det conf: {obj['ocr_confidence']:.3f})")
            if obj['ocr_matched_class']:
                print(f"  {ocr_match_status} OCR Match: {obj['ocr_matched_class']} (match conf: {obj['ocr_match_confidence']:.3f})")
            else:
                print(f"  📝 OCR: No class match (match conf: {obj['ocr_match_confidence']:.3f})")
        else:
            print(f"  📝 OCR: No text detected (det conf: {obj['ocr_confidence']:.3f})")
        
        # Display few-shot results (always show, even if None/0.0)
        if obj['fewshot_class']:
            print(f"  🎯 Few-Shot Match: {obj['fewshot_class']} (conf: {obj['fewshot_confidence']:.3f})")
        else:
            print(f"  🎯 Few-Shot: No match (conf: {obj['fewshot_confidence']:.3f})")
        print()
    
    # Step 3: Generate Enhanced Summary with all confidences
    print("\n📊 ENHANCED PIPELINE SUMMARY:")
    print("-" * 50)
    final_matches = sum(1 for obj in classified_objects if (obj['final_class'] == obj['class_name'] or obj['fewshot_class'] == obj['class_name']))
    objects_with_ocr = sum(1 for obj in classified_objects if obj['ocr_text'])
    ocr_classifier_matches = sum(1 for obj in classified_objects if obj['ocr_classifier_match'])
    fewshot_matches = sum(1 for obj in classified_objects if obj['fewshot_class'])
    
    final_agreement_rate = (final_matches/len(classified_objects))*100 if classified_objects else 0
    ocr_success_rate = (objects_with_ocr/len(classified_objects))*100 if classified_objects else 0
    ocr_agreement_rate = (ocr_classifier_matches/objects_with_ocr)*100 if objects_with_ocr > 0 else 0
    fewshot_usage = (fewshot_matches/len(classified_objects))*100 if classified_objects else 0
    
    # Average confidences for all methods
    avg_classifier_conf = np.mean([obj['classifier_confidence'] for obj in classified_objects])
    avg_ocr_det_conf = np.mean([obj['ocr_confidence'] for obj in classified_objects])
    avg_ocr_match_conf = np.mean([obj['ocr_match_confidence'] for obj in classified_objects])
    avg_fewshot_conf = np.mean([obj['fewshot_confidence'] for obj in classified_objects if obj['fewshot_class']]) if fewshot_matches > 0 else np.mean([obj['fewshot_confidence'] for obj in classified_objects])
    
    print(f"Total Objects: {len(classified_objects)}")
    print(f"Final Matches (incl. Few-Shot): {final_matches}/{len(classified_objects)}")
    print(f"Final Agreement Rate: {final_agreement_rate:.1f}%")
    print(f"Objects with OCR Text: {objects_with_ocr}/{len(classified_objects)}")
    print(f"OCR Success Rate: {ocr_success_rate:.1f}%")
    if objects_with_ocr > 0:
        print(f"OCR-Classifier Agreement: {ocr_classifier_matches}/{objects_with_ocr}")
        print(f"OCR Agreement Rate: {ocr_agreement_rate:.1f}%")
    print(f"Few-Shot Fallbacks Used: {fewshot_matches}/{len(classified_objects)} ({fewshot_usage:.1f}%)")
    
    # NEW: Print average confidences for all models
    print(f"\n📈 AVERAGE CONFIDENCES:")
    print(f"  Classifier: {avg_classifier_conf:.3f}")
    print(f"  OCR Detection: {avg_ocr_det_conf:.3f}")
    print(f"  OCR Match: {avg_ocr_match_conf:.3f}")
    print(f"  Few-Shot: {avg_fewshot_conf:.3f}")
    
    # Step 4: Visualization (only if we have objects)
    if classified_objects:
        print("\n🖼️  Generating visualizations...")
        
        # Create detection visualization (enhanced with OCR + few-shot)
        create_detection_visualization(original_image, classified_objects, output_path)
        
        # Create object grid visualization (enhanced with OCR + few-shot)
        create_object_grid_visualization(classified_objects, output_path)
        
        # Save individual cropped objects
        print("\n💾 Saving individual objects...")
        for i, obj in enumerate(classified_objects):
            obj_filename = f"{output_path}_object_{i+1}_{obj['final_class']}.png"
            # Convert RGB to BGR for OpenCV saving
            cv2.imwrite(obj_filename, cv2.cvtColor(obj['cropped_image'], cv2.COLOR_RGB2BGR))
            print(f"  💿 Saved: {Path(obj_filename).name}")
    
    return classified_objects

def main():
    """Main pipeline execution"""
    print("🚀 ENHANCED OBJECT DETECTION & CLASSIFICATION PIPELINE")
    print("YOLO + Classifier + OCR + Few-Shot Integration")
    print("=" * 70)
    
    # Load all models
    print("📦 Loading models...")
    yolo_model = load_yolo_model('best.pt')
    classifier_model = load_classifier_model('classifier_best.pth', num_classes)
    ocr_processor = OCRProcessor()
    print("✅ All models loaded successfully!")
    
    # Find images in cluster folder
    cluster_folder = Path('cluster')
    if not cluster_folder.exists():
        print(f"❌ Cluster folder not found: {cluster_folder}")
        return
    
    # Find all images in cluster folder
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.JPG', '*.JPEG', '*.PNG', '*.BMP']
    image_files = []
    for ext in image_extensions:
        image_files.extend(cluster_folder.glob(ext))
    
    if not image_files:
        print("❌ No images found in cluster folder!")
        return
    
    print(f"📁 Found {len(image_files)} images in cluster folder")
    
    # Process each image
    all_results = []
    
    for i, image_path in enumerate(image_files):
        print(f"\n📸 Processing image {i+1}/{len(image_files)}")
        results = process_single_image(str(image_path), yolo_model, classifier_model, ocr_processor)
        if results:
            all_results.extend(results)
        
        # Ask user if they want to continue after each image
        if i < len(image_files) - 1:
            response = input(f"\n⏭️  Process next image? (y/n): ").lower().strip()
            if response != 'y':
                print("⏹️  Pipeline stopped by user.")
                break
    
    # Final enhanced summary with all confidences
    if all_results:
        print(f"\n🎉 ENHANCED PIPELINE COMPLETED SUCCESSFULLY!")
        print(f"📈 Total objects processed: {len(all_results)}")
        
        # Calculate overall statistics
        final_matches = sum(1 for obj in all_results if (obj['final_class'] == obj['class_name'] or obj['fewshot_class'] == obj['class_name']))
        objects_with_ocr = sum(1 for obj in all_results if obj['ocr_text'])
        ocr_classifier_matches = sum(1 for obj in all_results if obj['ocr_classifier_match'])
        fewshot_matches = sum(1 for obj in all_results if obj['fewshot_class'])
        
        final_agreement_rate = (final_matches / len(all_results)) * 100
        ocr_success_rate = (objects_with_ocr / len(all_results)) * 100
        ocr_agreement_rate = (ocr_classifier_matches / objects_with_ocr) * 100 if objects_with_ocr > 0 else 0
        fewshot_usage = (fewshot_matches / len(all_results)) * 100 if all_results else 0
        
        # Average confidences for all methods (across all objects)
        avg_classifier_conf = np.mean([obj['classifier_confidence'] for obj in all_results])
        avg_ocr_det_conf = np.mean([obj['ocr_confidence'] for obj in all_results])
        avg_ocr_match_conf = np.mean([obj['ocr_match_confidence'] for obj in all_results])
        avg_fewshot_conf = np.mean([obj['fewshot_confidence'] for obj in all_results])  # Always include, even 0.0
        
        print(f"🤝 Overall Final Agreement (incl. Few-Shot): {final_agreement_rate:.1f}%")
        print(f"📝 OCR Text Detection Rate: {ocr_success_rate:.1f}%")
        if objects_with_ocr > 0:
            print(f"🔤 OCR-Classifier Agreement: {ocr_agreement_rate:.1f}%")
        print(f"🎯 Few-Shot Usage Rate: {fewshot_usage:.1f}%")
        
        # NEW: Print average confidences for all models
        print(f"\n📈 OVERALL AVERAGE CONFIDENCES:")
        print(f"  Classifier: {avg_classifier_conf:.3f}")
        print(f"  OCR Detection: {avg_ocr_det_conf:.3f}")
        print(f"  OCR Match: {avg_ocr_match_conf:.3f}")
        print(f"  Few-Shot: {avg_fewshot_conf:.3f}")
        
        print(f"\n💾 All results saved in 'pipeline_results/' folder")
        
        # Show final statistics
        print(f"\n📊 FINAL ENHANCED STATISTICS:")
        print("-" * 35)
        print(f"Total images processed: {min(i+1, len(image_files))}")
        print(f"Total objects detected: {len(all_results)}")
        print(f"Overall final agreement rate: {final_agreement_rate:.1f}%")
        print(f"OCR text detection rate: {ocr_success_rate:.1f}%")
        print(f"Few-shot fallback rate: {fewshot_usage:.1f}%")
        print(f"Avg classifier conf: {avg_classifier_conf:.3f}")
        print(f"Avg OCR det conf: {avg_ocr_det_conf:.3f}")
        print(f"Avg OCR match conf: {avg_ocr_match_conf:.3f}")
        print(f"Avg few-shot conf: {avg_fewshot_conf:.3f}")

if __name__ == '__main__':
    freeze_support()
    main()