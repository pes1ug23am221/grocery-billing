# main2.py - Enhanced Pipeline with One-Class Model Verification
import os
from pathlib import Path
from multiprocessing import freeze_support
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import cv2
import numpy as np

from config import class_names, num_classes
from models import load_yolo_model, load_classifier_model
from ocr import OCRProcessor
from pipeline import process_single_image

# One-Class Model Architecture (from your occ.py)
class SVDDNet(nn.Module):
    def __init__(self, latent_dim=128):
        super().__init__()
        self.backbone = models.efficientnet_b0(pretrained=True)
        self.backbone.classifier = nn.Identity()
        # Freeze early layers
        for param in self.backbone.features[:4].parameters():
            param.requires_grad = False
        self.fc = nn.Linear(1280, latent_dim)
        self.center = nn.Parameter(torch.zeros(1, latent_dim))
    
    def forward(self, x):
        feats = self.backbone(x)
        z = self.fc(feats)
        dist = torch.sum((z - self.center) ** 2, dim=1)
        return dist, z

class OneClassModelManager:
    def __init__(self, models_dir="models"):
        self.models_dir = Path(models_dir)
        self.models = {}
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        self.load_all_models()
    
    def load_all_models(self):
        """Load all one-class models from models directory"""
        if not self.models_dir.exists():
            print(f"⚠️  Models directory not found: {self.models_dir}")
            return
        
        model_files = list(self.models_dir.glob("*.pth"))
        if not model_files:
            print(f"⚠️  No .pth files found in {self.models_dir}")
            return
        
        print(f"🔍 Searching for one-class models in {self.models_dir}...")
        
        for model_path in model_files:
            class_name = model_path.stem  # e.g., "kurkure.pth" -> "kurkure"
            
            try:
                # Load model checkpoint
                ckpt = torch.load(model_path, map_location='cpu')
                
                # Create and load model
                model = SVDDNet()
                model.load_state_dict(ckpt['model_state'])
                model.center.data = ckpt['center']
                model.eval()
                
                self.models[class_name] = {
                    'model': model,
                    'threshold': ckpt['threshold']
                }
                print(f"✅ Loaded one-class model: {class_name} (threshold: {ckpt['threshold']:.4f})")
                
            except Exception as e:
                print(f"❌ Failed to load model {class_name}: {e}")
        
        print(f"📦 Total one-class models loaded: {len(self.models)}")
    
    def predict_single_image(self, image, model_name):
        """Run single image through specific one-class model"""
        if model_name not in self.models:
            return None, 0.0
        
        model_info = self.models[model_name]
        model = model_info['model']
        threshold = model_info['threshold']
        
        try:
            # Convert image to PIL if it's numpy array
            if isinstance(image, np.ndarray):
                image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            
            # Apply transform
            tensor = self.transform(image).unsqueeze(0)
            
            with torch.no_grad():
                dist, _ = model(tensor)
                dist_value = dist.item()
                
                # Calculate confidence (same as your occ.py)
                if dist_value < threshold:
                    conf = 1 - (dist_value / threshold)  # For matches
                else:
                    conf = np.exp(- (dist_value - threshold) / threshold)  # For non-matches
                
                conf = max(0, min(1, conf))  # Clamp to [0,1]
                
                return dist_value, conf
                
        except Exception as e:
            print(f"❌ Prediction error for {model_name}: {e}")
            return None, 0.0
    
    def predict_all_models(self, image):
        """Run image through all available one-class models"""
        results = {}
        
        for model_name in self.models.keys():
            distance, confidence = self.predict_single_image(image, model_name)
            if distance is not None:
                results[model_name] = {
                    'distance': distance,
                    'confidence': confidence,
                    'is_match': confidence > 0.35  # REDUCED THRESHOLD from 0.5 to 0.35
                }
        
        return results

def enhanced_process_single_image(image_path, yolo_model, classifier_model, ocr_processor, oneclass_manager, output_dir="pipeline_results"):
    """Enhanced pipeline with one-class model verification"""
    print(f"\n{'='*60}")
    print(f"PROCESSING: {Path(image_path).name}")
    print(f"{'='*60}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    image_stem = Path(image_path).stem
    output_path = os.path.join(output_dir, image_stem)
    
    # Step 1: YOLO Object Detection
    print("🔍 Step 1: YOLO Object Detection...")
    from detection import detect_and_crop_objects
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
    from classification import classify_objects
    from utils import deduplicate_objects_by_iou
    
    classified_objects = classify_objects(classifier_model, ocr_processor, detections)
    classified_objects = deduplicate_objects_by_iou(classified_objects)
    
    print(f"✅ Processed {len(classified_objects)} unique objects with classifier + OCR")
    
    # Step 2b: One-Class Model Verification
    print("\n🔬 Step 2b: One-Class Model Verification...")
    print("-" * 50)
    
    for i, obj in enumerate(classified_objects):
        print(f"\n🔄 Testing Object {i+1} ({obj['final_class_name']}) against all one-class models:")
        print("-" * 40)
        
        # Run through all one-class models
        oneclass_results = oneclass_manager.predict_all_models(obj['cropped_image'])
        
        if not oneclass_results:
            print("   No one-class models available for testing")
            continue
        
        # Display results for each model
        for model_name, result in oneclass_results.items():
            status = "✅ MATCH" if result['is_match'] else "❌ NO_MATCH"
            print(f"   {model_name:20s}: {status} (conf: {result['confidence']:.3f}, dist: {result['distance']:.3f})")
        
        # Store results in object
        obj['oneclass_results'] = oneclass_results
    
    # Display enhanced classification results
    print("\n🎓 CLASSIFICATION & OCR RESULTS:")
    print("-" * 50)
    for i, obj in enumerate(classified_objects):
        print(f"🔵 Object {i+1}:")
        print(f"  Detected: {obj['final_class_name']} (conf: {obj['final_confidence']:.3f})")
        
        if obj['ocr_text']:
            print(f"  📝 OCR Text: {obj['ocr_text']}")
        else:
            print("  📝 OCR Text: None")
        
        # Show best one-class match if available
        if 'oneclass_results' in obj and obj['oneclass_results']:
            best_match = max(obj['oneclass_results'].items(), key=lambda x: x[1]['confidence'])
            print(f"  🔬 Best One-Class Match: {best_match[0]} (conf: {best_match[1]['confidence']:.3f})")
        print()
    
    # Step 3: Generate Enhanced Summary
    print("\n📊 ENHANCED PIPELINE SUMMARY:")
    print("-" * 50)
    objects_with_ocr = sum(1 for obj in classified_objects if obj['ocr_text'])
    ocr_success_rate = (objects_with_ocr/len(classified_objects))*100 if classified_objects else 0
    
    print(f"Total Objects: {len(classified_objects)}")
    print(f"OCR Success Rate: {ocr_success_rate:.1f}%")
    
    # One-Class Model Summary
    if any('oneclass_results' in obj for obj in classified_objects):
        print("\n🔬 ONE-CLASS MODEL SUMMARY:")
        print("-" * 30)
        model_performance = {}
        
        for obj in classified_objects:
            if 'oneclass_results' in obj:
                for model_name, result in obj['oneclass_results'].items():
                    if model_name not in model_performance:
                        model_performance[model_name] = {'total_tested': 0, 'matches': 0}
                    
                    model_performance[model_name]['total_tested'] += 1
                    if result['is_match']:  # Using the reduced 0.35 threshold
                        model_performance[model_name]['matches'] += 1
        
        for model_name, stats in model_performance.items():
            match_rate = (stats['matches'] / stats['total_tested']) * 100
            print(f"  {model_name}: {stats['matches']}/{stats['total_tested']} matches ({match_rate:.1f}%)")
    
    # Continue with existing billing and visualization (simplified)
    print("\n💰 Billing and visualization would continue here...")
    
    # For now, just return the enhanced objects
    return classified_objects

def main():
    """Enhanced main pipeline with one-class model verification"""
    print("🚀 ENHANCED OBJECT DETECTION & CLASSIFICATION PIPELINE")
    print("YOLO + Classifier + OCR + One-Class Model Integration")
    print("=" * 70)
    
    # Load all models
    print("📦 Loading models...")
    yolo_model = load_yolo_model('best.pt')
    classifier_model = load_classifier_model('classifier_best.pth', num_classes)
    ocr_processor = OCRProcessor()
    
    # Load one-class models
    print("\n🔬 Loading One-Class Models...")
    oneclass_manager = OneClassModelManager("models")
    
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
        results = enhanced_process_single_image(
            str(image_path), yolo_model, classifier_model, ocr_processor, oneclass_manager
        )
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
        print(f"\n🎉 ENHANCED PIPELINE COMPLETED SUCCESSFULLY!")
        print(f"📈 Total objects processed: {len(all_results)}")
        
        # One-class model usage summary
        objects_with_oneclass = sum(1 for obj in all_results if 'oneclass_results' in obj)
        print(f"🔬 Objects tested with one-class models: {objects_with_oneclass}/{len(all_results)}")
        
        # Final one-class model performance
        total_matches = 0
        total_tests = 0
        for obj in all_results:
            if 'oneclass_results' in obj:
                for result in obj['oneclass_results'].values():
                    total_tests += 1
                    if result['is_match']:
                        total_matches += 1
        
        if total_tests > 0:
            overall_match_rate = (total_matches / total_tests) * 100
            print(f"🔬 Overall one-class match rate: {overall_match_rate:.1f}% ({total_matches}/{total_tests})")

if __name__ == '__main__':
    freeze_support()
    main()