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

def load_classifier_model(model_path, num_classes):
    """Load the EfficientNet-B0 classifier model"""
    from torchvision.models import efficientnet_b0
    import torch.nn as nn
    
    model = efficientnet_b0()
    model.classifier = nn.Sequential(
        nn.Dropout(0.2), 
        nn.Linear(model.classifier[1].in_features, num_classes)
    )
    
    checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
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

def classify_objects(classifier_model, detections):
    """Classify cropped objects using the classifier model"""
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
        
        # Combine detection and classification info
        object_info = {
            **detection,
            'classifier_class_id': classifier_class,
            'classifier_class_name': classifier_class_name,
            'classifier_confidence': classifier_conf,
            'classification_match': detection['class_id'] == classifier_class
        }
        
        classified_objects.append(object_info)
    
    return classified_objects

def create_detection_visualization(original_image, classified_objects, output_path=None):
    """Create visualization of detection results"""
    fig, ax = plt.subplots(1, 1, figsize=(15, 10))
    ax.imshow(original_image)
    ax.set_title('YOLO Object Detection with Classification Results', fontsize=16, fontweight='bold')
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
        
        # Add label
        label = (f"YOLO: {obj['class_name']} ({obj['confidence']:.2f})\n"
                f"Classifier: {obj['classifier_class_name']} ({obj['classifier_confidence']:.2f})")
        
        ax.text(x1, y1-10, label, fontsize=9, color=color, weight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.9))
    
    plt.tight_layout()
    if output_path:
        plt.savefig(f"{output_path}_detection_results.png", dpi=300, bbox_inches='tight')
        print(f"  📄 Saved: {Path(output_path).name}_detection_results.png")
    plt.show()
    plt.close()  # Close the figure to prevent multiple displays

def create_object_grid_visualization(classified_objects, output_path=None):
    """Create grid visualization of classified objects"""
    num_objects = len(classified_objects)
    if num_objects == 0:
        return
    
    # Calculate grid size
    cols = min(3, num_objects)
    rows = (num_objects + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    fig.suptitle('Individual Object Classification Results', fontsize=16, fontweight='bold')
    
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
            
            # Create title with both detection and classification info
            match_status = "✓ MATCH" if obj['classification_match'] else "✗ MISMATCH"
            color = "green" if obj['classification_match'] else "red"
            title = (f"Object {idx+1}\n"
                    f"YOLO: {obj['class_name']} ({obj['confidence']:.2f})\n"
                    f"Classifier: {obj['classifier_class_name']} ({obj['classifier_confidence']:.2f})\n"
                    f"{match_status}")
            
            axes[idx].set_title(title, fontsize=11, weight='bold', color=color)
            axes[idx].axis('off')
    
    # Hide empty subplots
    for idx in range(num_objects, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    if output_path:
        plt.savefig(f"{output_path}_classified_objects.png", dpi=300, bbox_inches='tight')
        print(f"  📄 Saved: {Path(output_path).name}_classified_objects.png")
    plt.show()
    plt.close()  # Close the figure to prevent multiple displays

def process_single_image(image_path, yolo_model, classifier_model, output_dir="pipeline_results"):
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
    
    # Step 2: Classifier Object Classification
    print("\n🎯 Step 2: Classifier Object Classification...")
    classified_objects = classify_objects(classifier_model, detections)
    
    print(f"✅ Classified {len(classified_objects)} objects")
    
    # Display classification results
    print("\n🎓 CLASSIFICATION RESULTS:")
    print("-" * 50)
    for i, obj in enumerate(classified_objects):
        match_status = "MATCH ✓" if obj['classification_match'] else "MISMATCH ✗"
        status_color = "🟢" if obj['classification_match'] else "🔴"
        print(f"{status_color} Object {i+1}:")
        print(f"  YOLO: {obj['class_name']} (conf: {obj['confidence']:.3f})")
        print(f"  Classifier: {obj['classifier_class_name']} (conf: {obj['classifier_confidence']:.3f})")
        print(f"  Status: {match_status}")
        print()
    
    # Step 3: Generate Summary
    print("\n📊 PIPELINE SUMMARY:")
    print("-" * 50)
    matches = sum(1 for obj in classified_objects if obj['classification_match'])
    agreement_rate = (matches/len(classified_objects))*100 if classified_objects else 0
    print(f"Total Objects: {len(classified_objects)}")
    print(f"Detection-Classification Matches: {matches}/{len(classified_objects)}")
    print(f"Agreement Rate: {agreement_rate:.1f}%")
    
    # Step 4: Visualization (only if we have objects)
    if classified_objects:
        print("\n🖼️  Generating visualizations...")
        
        # Create detection visualization
        create_detection_visualization(original_image, classified_objects, output_path)
        
        # Create object grid visualization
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
    print("🚀 INITIALIZING OBJECT DETECTION & CLASSIFICATION PIPELINE")
    print("=" * 70)
    
    # Load models
    print("📦 Loading models...")
    yolo_model = load_yolo_model('best.pt')
    classifier_model = load_classifier_model('classifier_best.pth', num_classes)
    print("✅ Models loaded successfully!")
    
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
        results = process_single_image(str(image_path), yolo_model, classifier_model)
        if results:
            all_results.extend(results)
        
        # Ask user if they want to continue after each image
        if i < len(image_files) - 1:
            response = input(f"\n⏭️  Process next image? (y/n): ").lower().strip()
            if response != 'y':
                print("⏹️  Pipeline stopped by user.")
                break
    
    # Final summary
    if all_results:
        print(f"\n🎉 PIPELINE COMPLETED SUCCESSFULLY!")
        print(f"📈 Total objects processed: {len(all_results)}")
        
        # Calculate overall agreement rate
        matches = sum(1 for obj in all_results if obj['classification_match'])
        agreement_rate = (matches / len(all_results)) * 100
        print(f"🤝 Overall YOLO-Classifier Agreement: {agreement_rate:.1f}%")
        
        print(f"\n💾 All results saved in 'pipeline_results/' folder")
        
        # Show final statistics
        print(f"\n📊 FINAL STATISTICS:")
        print("-" * 30)
        print(f"Total images processed: {min(i+1, len(image_files))}")
        print(f"Total objects detected: {len(all_results)}")
        print(f"Overall agreement rate: {agreement_rate:.1f}%")

if __name__ == '__main__':
    main()