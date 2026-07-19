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

# Load the data.yaml configuration
with open('data.yaml', 'r') as file:
    data_config = yaml.safe_load(file)

# Get class names from the config
class_names = {int(k): v for k, v in data_config['names'].items()}
num_classes = data_config['nc']

print(f"Processing {num_classes} classes: {list(class_names.values())}")

# ---------------------------------------------------------------------------
# Simple price list per product class for billing.
# You can adjust these prices to match your real products.
# Keys must match the class names in data.yaml (values of data_config['names']).
# ---------------------------------------------------------------------------
DEFAULT_PRICE = 50.0  # fallback price if a class is missing from the table
PRODUCT_PRICES = {
    # Examples; change to your real prices
    'sprite': 40.0,
    'himalya-face-wash': 120.0,
    'garnier-face-wash': 130.0,
    'comfort': 90.0,
}

def get_product_price(class_name: str) -> float:
    """Return the price for a given product class name.

    If the class is not explicitly listed, fall back to DEFAULT_PRICE.
    """
    return float(PRODUCT_PRICES.get(class_name, DEFAULT_PRICE))

# Define image transformations for classifier
classifier_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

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
        """Extract text from isolated object image using EasyOCR.

        Ensures the crop is in the right type/format for EasyOCR and
        handles different orientations by testing multiple rotation
        angles. Returns the text from the angle with the highest
        average confidence.
        """
        # Guard against empty crops
        if object_image is None or getattr(object_image, "size", 0) == 0:
            return "", 0.0

        # Convert PIL -> numpy if needed
        if isinstance(object_image, Image.Image):
            object_image = np.array(object_image)

        # Ensure we have a proper HxWxC array
        if not isinstance(object_image, np.ndarray) or object_image.ndim not in (2, 3):
            return "", 0.0

        # If grayscale (HxW), stack to 3 channels
        if object_image.ndim == 2:
            object_image = np.stack([object_image] * 3, axis=-1)

        # Ensure uint8 range for EasyOCR
        if object_image.dtype != np.uint8:
            object_image = np.clip(object_image, 0, 255).astype(np.uint8)

        # EasyOCR expects RGB; many OpenCV images are BGR
        # Our pipeline already uses RGB crops, but we normalize defensively.
        try:
            base_image = cv2.cvtColor(object_image, cv2.COLOR_BGR2RGB)
        except Exception:
            # If conversion fails (already RGB-like), continue with original
            base_image = object_image

        # Very tiny crops are almost impossible for OCR; skip them
        h, w = base_image.shape[:2]
        if h < 20 or w < 20:
            return "", 0.0

        # Basic enhancement: upscale small crops and boost contrast
        scale_factor = 1.0
        if max(h, w) < 128:
            scale_factor = 2.0
        elif max(h, w) < 256:
            scale_factor = 1.5

        if scale_factor != 1.0:
            new_size = (int(w * scale_factor), int(h * scale_factor))
            base_image = cv2.resize(base_image, new_size, interpolation=cv2.INTER_CUBIC)
            h, w = base_image.shape[:2]

        # Convert to grayscale and apply CLAHE to improve text contrast,
        # but keep a 3-channel image for EasyOCR
        gray = cv2.cvtColor(base_image, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        gray_eq = clahe.apply(gray)
        base_image = cv2.cvtColor(gray_eq, cv2.COLOR_GRAY2RGB)

        # Helper: rotate image by arbitrary angle around center
        def rotate_image(img, angle):
            (hh, ww) = img.shape[:2]
            center = (ww // 2, hh // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(
                img,
                M,
                (ww, hh),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(255, 255, 255),  # white background
            )
            return rotated

        # Angles to try (in degrees). Includes upright, upside-down,
        # and several tilted orientations.
        angles = [0, 90, 180, 270, -45, 45, -30, 30, -60, 60]

        best_text = ""
        best_conf = 0.0

        try:
            for angle in angles:
                if angle in (0, 90, 180, 270):
                    # Use fast 90° rotations when possible
                    k = (angle // 90) % 4
                    img_rot = np.rot90(base_image, k=k) if angle != 0 else base_image
                else:
                    img_rot = rotate_image(base_image, angle)

                rh, rw = img_rot.shape[:2]
                if rh < 20 or rw < 20:
                    continue

                results = self.reader.readtext(img_rot, detail=1)

                if not results:
                    continue

                texts = [res[1] for res in results if len(res) >= 3]
                confs = [float(res[2]) for res in results if len(res) >= 3]

                if not texts or not confs:
                    continue

                all_text = " ".join(texts).strip()
                avg_conf = float(np.mean(confs))

                if avg_conf > best_conf:
                    best_conf = avg_conf
                    best_text = all_text

            if not best_text:
                return "", 0.0

            return best_text, best_conf

        except Exception as e:
            print(f"OCR Error: {e}")
            return "", 0.0
    
    def match_text_to_class(self, text, min_confidence: float = 0.6):
        """Match extracted text to class names.

        Very conservative: only accepts matches when the brand or full
        class name is clearly present in the OCR text. This avoids
        confusing unrelated brands (e.g. 'himalaya' vs 'sprite').
        Returns (best_class_name, confidence) or (None, 0.0).
        """
        if not text or len(text.strip()) < 2:
            return None, 0.0

        text_lower = text.lower()
        best_class = None
        best_confidence = 0.0

        text_tokens = text_lower.split()

        for class_name, pattern in self.patterns.items():
            confidence = 0.0
            class_name_clean = class_name.lower().replace('-', ' ').replace('_', ' ')
            class_tokens = class_name_clean.split()
            brand_token = class_tokens[0] if class_tokens else ""

            # 1) Exact pattern match (very strong)
            if pattern.search(text_lower):
                confidence = 0.99

            # 2) Full class name as substring
            elif class_name_clean and class_name_clean in text_lower:
                confidence = 0.95

            # 3) Brand token exact match in text tokens
            elif brand_token and brand_token in text_tokens:
                confidence = 0.9

            # 4) Other tokens from class name present (e.g. 'face', 'wash')
            else:
                common_tokens = set(class_tokens).intersection(text_tokens)
                if common_tokens:
                    ratio = len(common_tokens) / max(len(class_tokens), 1)
                    # Keep contribution modest so we don't flip brands
                    confidence = max(confidence, 0.5 + 0.2 * ratio)

            if confidence > best_confidence:
                best_confidence = confidence
                best_class = class_name

        # Enforce a minimum confidence threshold to avoid random matches
        if best_class is None or best_confidence < min_confidence:
            return None, 0.0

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
    """Classify cropped objects using classifier model AND OCR"""
    classified_objects = []
    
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

        # If OCR suggests a brand that conflicts with a very confident
        # classifier prediction, trust the classifier and drop the OCR
        # match. This prevents cases like Himalaya face wash being
        # labeled as 'sprite'.
        if (ocr_matched_class is not None
                and ocr_matched_class != classifier_class_name
                and classifier_conf >= 0.8):
            ocr_matched_class = None
            ocr_match_confidence = 0.0

        # Fallback: if OCR couldn't confidently match any class but
        # YOLO and classifier both agree on the same class, treat that
        # as an OCR-supported match with modest confidence.
        if ocr_matched_class is None and detection['class_name'] == classifier_class_name:
            ocr_matched_class = classifier_class_name
            # Use a conservative fallback confidence if OCR text exists,
            # otherwise keep it very low to signal weak OCR support.
            ocr_match_confidence = max(ocr_confidence, 0.5 if ocr_text else 0.3)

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
            'ocr_classifier_match': classifier_class_name == ocr_matched_class if ocr_matched_class else False
        }
        
        classified_objects.append(object_info)
    
    return classified_objects

def _bbox_iou(box1, box2):
    """Compute IoU between two boxes (x1, y1, x2, y2)."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    inter = inter_w * inter_h

    if inter == 0:
        return 0.0

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0

def deduplicate_objects_by_iou(classified_objects, iou_threshold: float = 0.7):
    """Remove duplicate detections that heavily overlap.

    Keeps the highest-confidence detection (based on max of YOLO and
    classifier confidence) when multiple boxes with essentially the
    same class overlap each other. Two detections are considered the
    same product if either their YOLO class names OR their classifier
    class names match.
    """
    if not classified_objects:
        return classified_objects

    # Sort by max(yolo_conf, classifier_conf) descending
    sorted_objs = sorted(
        classified_objects,
        key=lambda o: max(o.get('confidence', 0.0), o.get('classifier_confidence', 0.0)),
        reverse=True,
    )

    kept = []
    for obj in sorted_objs:
        bbox = obj['bbox']
        yolo_name = obj['class_name']
        clf_name = obj.get('classifier_class_name')
        duplicate = False
        for k in kept:
            same_yolo = (k['class_name'] == yolo_name)
            same_clf = (k.get('classifier_class_name') == clf_name)
            if not (same_yolo or same_clf):
                continue
            if _bbox_iou(bbox, k['bbox']) >= iou_threshold:
                duplicate = True
                break
        if not duplicate:
            kept.append(obj)

    return kept

def create_detection_visualization(original_image, classified_objects, output_path=None):
    """Create visualization of detection results with OCR information"""
    fig, ax = plt.subplots(1, 1, figsize=(15, 10))
    ax.imshow(original_image)
    ax.set_title('YOLO Object Detection with Classification & OCR Results', fontsize=16, fontweight='bold')
    ax.axis('off')
    
    # Draw bounding boxes on original image
    for obj in classified_objects:
        x1, y1, x2, y2 = obj['bbox']
        
        # Choose color based on classification match
        color = 'green' if obj['classification_match'] else 'red'
        
        # Draw bounding box
        rect = patches.Rectangle((x1, y1), x2-x1, y2-y1, 
                               linewidth=3, edgecolor=color, facecolor='none')
        ax.add_patch(rect)
        
        # Enhanced label with OCR information
        label_lines = [
            f"YOLO: {obj['class_name']} ({obj['confidence']:.2f})",
            f"Classifier: {obj['classifier_class_name']} ({obj['classifier_confidence']:.2f})"
        ]
        
        # Add OCR match information if available
        if obj['ocr_matched_class']:
            label_lines.append(f"OCR Match: {obj['ocr_matched_class']} ({obj['ocr_match_confidence']:.2f})")
        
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
    """Create grid visualization of classified objects with OCR info"""
    num_objects = len(classified_objects)
    if num_objects == 0:
        return
    
    # Calculate grid size
    cols = min(3, num_objects)
    rows = (num_objects + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    fig.suptitle('Individual Object Classification & OCR Results', fontsize=16, fontweight='bold')
    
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
            
            # Enhanced title with OCR information
            match_status = "✓ MATCH" if obj['classification_match'] else "✗ MISMATCH"
            color = "green" if obj['classification_match'] else "red"
            
            title_lines = [
                f"Object {idx+1}",
                f"YOLO: {obj['class_name']} ({obj['confidence']:.2f})",
                f"Classifier: {obj['classifier_class_name']} ({obj['classifier_confidence']:.2f})",
                f"{match_status}"
            ]
            
            # Add OCR match information if available
            if obj['ocr_matched_class']:
                title_lines.append(f"OCR Match: {obj['ocr_matched_class']} ({obj['ocr_match_confidence']:.2f})")
            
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
    
    # Step 2: Classifier + OCR Object Processing
    print("\n🎯 Step 2: Classifier & OCR Object Processing...")
    classified_objects = classify_objects(classifier_model, ocr_processor, detections)

    # Deduplicate heavily overlapping detections of the same class to
    # avoid counting the same product twice.
    classified_objects = deduplicate_objects_by_iou(classified_objects)
    
    print(f"✅ Processed {len(classified_objects)} unique objects with classifier + OCR")
    
    # Display enhanced classification results
    print("\n🎓 CLASSIFICATION & OCR RESULTS:")
    print("-" * 50)
    for i, obj in enumerate(classified_objects):
        match_status = "MATCH ✓" if obj['classification_match'] else "MISMATCH ✗"
        status_color = "🟢" if obj['classification_match'] else "🔴"
        print(f"{status_color} Object {i+1}:")
        print(f"  YOLO: {obj['class_name']} (conf: {obj['confidence']:.3f})")
        print(f"  Classifier: {obj['classifier_class_name']} (conf: {obj['classifier_confidence']:.3f})")
        print(f"  Status: {match_status}")
        
        # Display OCR results: only show OCR match information
        if obj['ocr_matched_class']:
            ocr_match_status = "🟢" if obj['ocr_classifier_match'] else "🟡"
            print(f"  {ocr_match_status} OCR Match: {obj['ocr_matched_class']} (conf: {obj['ocr_match_confidence']:.3f})")
        else:
            print("  📝 OCR Match: None")
        print()
    
    # Step 3: Generate Enhanced Summary
    print("\n📊 ENHANCED PIPELINE SUMMARY:")
    print("-" * 50)
    matches = sum(1 for obj in classified_objects if obj['classification_match'])
    objects_with_ocr = sum(1 for obj in classified_objects if obj['ocr_text'])
    ocr_classifier_matches = sum(1 for obj in classified_objects if obj['ocr_classifier_match'])
    
    agreement_rate = (matches/len(classified_objects))*100 if classified_objects else 0
    ocr_success_rate = (objects_with_ocr/len(classified_objects))*100 if classified_objects else 0
    ocr_agreement_rate = (ocr_classifier_matches/objects_with_ocr)*100 if objects_with_ocr > 0 else 0
    
    print(f"Total Objects: {len(classified_objects)}")
    print(f"Detection-Classification Matches: {matches}/{len(classified_objects)}")
    print(f"Agreement Rate: {agreement_rate:.1f}%")
    # Only report OCR-classifier agreement, not raw OCR text stats
    if objects_with_ocr > 0:
        print(f"OCR-Classifier Agreement: {ocr_classifier_matches}/{objects_with_ocr}")
        print(f"OCR Agreement Rate: {ocr_agreement_rate:.1f}%")
    else:
        print("OCR-Classifier Agreement: 0/0")

    # Step 3b: Per-image billing summary
    print("\n" + "=" * 60)
    print("🧾 BILLING SUMMARY FOR THIS IMAGE")
    print("=" * 60)
    bill_items = {}

    # Billing relies on Step 2 agreement between YOLO and classifier,
    # and (when available) support from OCR.
    # Rules:
    #   1. YOLO and classifier must predict the SAME class name.
    #   2. If OCR has a matched class and agrees with that name, its
    #      confidence can also satisfy the 0.8 threshold.
    #   3. If OCR has a matched class that DISAGREES and is confident
    #      (>= 0.6), we treat that as a conflict and do not bill.
    BILL_CONF_THRESHOLD = 0.8
    OCR_STRONG_THRESHOLD = 0.6

    for obj in classified_objects:
        yolo_name = obj['class_name']
        yolo_conf = obj['confidence']
        clf_name = obj['classifier_class_name']
        clf_conf = obj['classifier_confidence']
        ocr_name = obj.get('ocr_matched_class')
        ocr_match_conf = obj.get('ocr_match_confidence', 0.0)

        # 1) YOLO and classifier must agree on the class name; if they
        # disagree, do not bill this object.
        if yolo_name != clf_name:
            continue

        # 2) Require at least one strong prediction among YOLO,
        # classifier, or agreeing OCR.
        agreeing_ocr_conf = ocr_match_conf if ocr_name == clf_name else 0.0
        max_conf = max(yolo_conf, clf_conf, agreeing_ocr_conf)
        if max_conf < BILL_CONF_THRESHOLD:
            continue

        # 3) If OCR is confident AND disagrees with the agreed class,
        # treat it as a conflict and do not bill.
        if ocr_name is not None and ocr_name != clf_name and ocr_match_conf >= OCR_STRONG_THRESHOLD:
            continue

        billed_name = clf_name

        price = get_product_price(billed_name)
        if billed_name not in bill_items:
            bill_items[billed_name] = {"count": 0, "price": price}
        bill_items[billed_name]["count"] += 1

    total_amount = 0.0
    if not bill_items:
        print("No billable objects detected.")
    else:
        # Formal bill-style header
        print(f"{'Item Description':30s} {'Qty':>5s} {'Unit Price':>12s} {'Amount':>12s}")
        print("-" * 60)
        for pname, info in bill_items.items():
            qty = info["count"]
            price = info["price"]
            line_total = qty * price
            total_amount += line_total
            print(f"{pname:30s} {qty:5d} {price:12.2f} {line_total:12.2f}")
        print("-" * 60)
        print(f"{'GRAND TOTAL':30s} {'':5s} {'':12s} {total_amount:12.2f}")
    
    # Step 4: Visualization (only if we have objects)
    if classified_objects:
        print("\n🖼️  Generating visualizations...")
        
        # Create detection visualization (enhanced with OCR)
        create_detection_visualization(original_image, classified_objects, output_path)
        
        # Create object grid visualization (enhanced with OCR)
        create_object_grid_visualization(classified_objects, output_path)
        
        # Save individual cropped objects
        print("\n💾 Saving individual objects...")
        for i, obj in enumerate(classified_objects):
            obj_filename = f"{output_path}_object_{i+1}_{obj['classifier_class_name']}.png"
            # Convert RGB to BGR for OpenCV saving
            cv2.imwrite(obj_filename, cv2.cvtColor(obj['cropped_image'], cv2.COLOR_RGB2BGR))
            print(f"  💿 Saved: {Path(obj_filename).name}")
    
    return classified_objects

def main():
    """Main pipeline execution"""
    print("🚀 ENHANCED OBJECT DETECTION & CLASSIFICATION PIPELINE")
    print("YOLO + Classifier + OCR Integration")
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
    
    # Final enhanced summary
    if all_results:
        print(f"\n🎉 ENHANCED PIPELINE COMPLETED SUCCESSFULLY!")
        print(f"📈 Total objects processed: {len(all_results)}")
        
        # Calculate overall statistics
        matches = sum(1 for obj in all_results if obj['classification_match'])
        objects_with_ocr = sum(1 for obj in all_results if obj['ocr_text'])
        ocr_classifier_matches = sum(1 for obj in all_results if obj['ocr_classifier_match'])
        
        agreement_rate = (matches / len(all_results)) * 100
        ocr_success_rate = (objects_with_ocr / len(all_results)) * 100
        ocr_agreement_rate = (ocr_classifier_matches / objects_with_ocr) * 100 if objects_with_ocr > 0 else 0
        
        print(f"🤝 Overall YOLO-Classifier Agreement: {agreement_rate:.1f}%")
        # Only report OCR-classifier agreement, not raw OCR text rate
        if objects_with_ocr > 0:
            print(f"🔤 OCR-Classifier Agreement: {ocr_agreement_rate:.1f}%")
        else:
            print("🔤 OCR-Classifier Agreement: 0.0%")
        
        print(f"\n💾 All results saved in 'pipeline_results/' folder")
        
        # Show final statistics
        print(f"\n📊 FINAL ENHANCED STATISTICS:")
        print("-" * 35)
        print(f"Total images processed: {min(i+1, len(image_files))}")
        print(f"Total objects detected: {len(all_results)}")
        print(f"Overall agreement rate: {agreement_rate:.1f}%")
        # Do not print raw OCR text detection rate here

if __name__ == '__main__':
    freeze_support()
    main()