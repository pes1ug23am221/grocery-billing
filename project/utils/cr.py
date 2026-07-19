# YOLO Object Isolation + OCR Pipeline
# Isolates objects with YOLO, then runs OCR on each object

import os
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import easyocr
from multiprocessing import freeze_support
import re

class EasyOCRProcessor:
    def __init__(self):
        print("🚀 Initializing EasyOCR...")
        # Initialize EasyOCR reader (English language)
        self.reader = easyocr.Reader(['en'])
        print("✅ EasyOCR Loaded")
        
        self.class_names = [
            'Ariel', 'axe perfume', 'cinthol-soap', 'comfort', 'dettol',
            'garnier-face-cream', 'head-and-shoulder', 'himalya-face-wash',
            'loreal', 'maggie', 'nivea-body-lotion', 'ponds-cream',
            'savlon-handwash', 'sprite', 'wild-stone-powder', 'wild-stone-soap'
        ]
        
        # Create search patterns for each class
        self.patterns = {}
        for class_name in self.class_names:
            pattern = class_name.lower().replace('-', ' ').replace('_', ' ')
            self.patterns[class_name] = re.compile(r'\b' + re.escape(pattern) + r'\b', re.IGNORECASE)
        
        print(f"🎯 OCR Target Classes: {self.class_names}")
    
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
            print(f"      OCR Error: {e}")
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

class YOLO_OCR_Pipeline:
    def __init__(self, yolo_weights):
        print("🚀 Initializing YOLO Object Isolation + OCR Pipeline...")
        
        # Load YOLO
        self.yolo_model = YOLO(yolo_weights)
        print("✅ YOLO Model Loaded")
        
        # Load EasyOCR
        self.ocr = EasyOCRProcessor()
        
        print(f"YOLO detection classes: {self.yolo_model.names}")
    
    def isolate_and_process_objects(self, image_path):
        """Isolate objects with YOLO and run OCR on each object"""
        print("\n" + "="*80)
        print(f"🖼️ PROCESSING IMAGE: {os.path.basename(image_path)}")
        print("="*80)
        
        # Load image
        image = cv2.imread(str(image_path))
        if image is None:
            print("❌ Failed to load image")
            return None
        
        original_image = image.copy()
        
        # Step 1: YOLO Object Isolation
        print("\n1️⃣ YOLO OBJECT ISOLATION")
        print("-" * 40)
        results = self.yolo_model(image, conf=0.25, verbose=False)
        
        isolated_objects = []
        for r in results:
            boxes = r.boxes
            if boxes is not None and len(boxes) > 0:
                for i, box in enumerate(boxes):
                    cls = int(box.cls[0])
                    conf = float(box.conf[0])
                    bbox = box.xyxy[0].cpu().numpy().astype(int)
                    
                    # Extract and isolate object from image
                    x1, y1, x2, y2 = bbox
                    
                    # Add padding to ensure we capture the whole object
                    padding = 15
                    x1 = max(0, x1 - padding)
                    y1 = max(0, y1 - padding)
                    x2 = min(image.shape[1], x2 + padding)
                    y2 = min(image.shape[0], y2 + padding)
                    
                    # Isolate the object
                    isolated_object = image[y1:y2, x1:x2]
                    
                    if isolated_object.size == 0:
                        continue
                    
                    object_info = {
                        'id': i,
                        'bbox': bbox,
                        'isolated_image': isolated_object,
                        'yolo_class': self.yolo_model.names[cls],
                        'yolo_confidence': conf,
                        'ocr_text': "",
                        'ocr_confidence': 0.0,
                        'matched_class': None,
                        'match_confidence': 0.0
                    }
                    isolated_objects.append(object_info)
                    
                    print(f"   📦 Isolated Object {i+1}: {self.yolo_model.names[cls]} (YOLO: {conf:.3f})")
                    print(f"      Location: [{x1}, {y1}, {x2}, {y2}]")
                    print(f"      Size: {isolated_object.shape[1]}x{isolated_object.shape[0]} pixels")
        
        if not isolated_objects:
            print("   ❌ No objects detected for isolation!")
            return None
        
        print(f"   ✅ Successfully isolated {len(isolated_objects)} objects")
        
        # Step 2: OCR on Each Isolated Object
        print("\n2️⃣ OCR TEXT DETECTION ON ISOLATED OBJECTS")
        print("-" * 40)
        
        for i, obj in enumerate(isolated_objects):
            print(f"\n   🔍 Running OCR on Object {i+1} ({obj['yolo_class']}):")
            
            # Run OCR on the isolated object
            ocr_text, ocr_confidence = self.ocr.extract_text_from_object(obj['isolated_image'])
            obj['ocr_text'] = ocr_text
            obj['ocr_confidence'] = ocr_confidence
            
            # Match OCR text to classes
            matched_class, match_confidence = self.ocr.match_text_to_class(ocr_text)
            obj['matched_class'] = matched_class
            obj['match_confidence'] = match_confidence
            
            print(f"      📝 Detected Text: '{ocr_text}'")
            print(f"      🎯 OCR Confidence: {ocr_confidence:.3f}")
            print(f"      🔤 Matched Class: {matched_class if matched_class else 'None'}")
            print(f"      📊 Match Confidence: {match_confidence:.3f}")
            
            # Save individual isolated object image for inspection
            object_output_path = f"isolated_objects/obj_{i+1}_{os.path.basename(image_path)}"
            os.makedirs("isolated_objects", exist_ok=True)
            cv2.imwrite(object_output_path, obj['isolated_image'])
            print(f"      💾 Saved isolated object: {object_output_path}")
        
        # Step 3: Results Summary
        print("\n3️⃣ OCR RESULTS SUMMARY")
        print("-" * 40)
        
        # Count successful OCR detections
        successful_ocr = sum(1 for obj in isolated_objects if obj['ocr_text'])
        high_confidence_matches = sum(1 for obj in isolated_objects if obj['match_confidence'] > 0.7)
        
        print(f"   📈 OCR Statistics:")
        print(f"      Total objects isolated: {len(isolated_objects)}")
        print(f"      Objects with text detected: {successful_ocr}")
        print(f"      High-confidence matches: {high_confidence_matches}")
        print(f"      OCR Success Rate: {(successful_ocr/len(isolated_objects))*100:.1f}%")
        
        # Show text found for each object
        print(f"\n   📋 Detected Text per Object:")
        for i, obj in enumerate(isolated_objects):
            if obj['ocr_text']:
                status = "✅" if obj['match_confidence'] > 0.7 else "⚠️"
                print(f"      Object {i+1}: {status} '{obj['ocr_text']}' → {obj['matched_class']} ({obj['match_confidence']:.3f})")
            else:
                print(f"      Object {i+1}: ❌ No text detected")
        
        # Create annotated result image
        annotated_image = original_image.copy()
        for obj in isolated_objects:
            x1, y1, x2, y2 = obj['bbox']
            
            # Choose color based on OCR success
            if obj['match_confidence'] > 0.7:
                color = (0, 255, 0)  # Green - High confidence match
            elif obj['ocr_text']:
                color = (0, 255, 255)  # Yellow - Text detected but low confidence
            else:
                color = (0, 0, 255)  # Red - No text detected
            
            # Draw bounding box
            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 3)
            
            # Create label
            if obj['matched_class']:
                label = f"{obj['matched_class']} ({obj['match_confidence']:.2f})"
            else:
                label = f"{obj['yolo_class']} (No OCR)"
            
            # Draw label background
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(annotated_image, (x1, y1 - label_size[1] - 15), 
                         (x1 + label_size[0], y1), color, -1)
            
            # Draw label text
            cv2.putText(annotated_image, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Add OCR text if available
            if obj['ocr_text'] and len(obj['ocr_text']) < 30:  # Only show short texts
                text_label = f"OCR: {obj['ocr_text']}"
                text_size = cv2.getTextSize(text_label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
                cv2.putText(annotated_image, text_label, (x1, y2 + 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
        
        return {
            'isolated_objects': isolated_objects,
            'annotated_image': annotated_image,
            'total_objects': len(isolated_objects),
            'successful_ocr': successful_ocr,
            'high_confidence_matches': high_confidence_matches
        }

def main():
    # Configuration
    YOLO_WEIGHTS = 'best.pt'
    IMAGES_FOLDER = 'ocr'
    OUTPUT_DIR = 'yolo_ocr_results'
    
    # Create output directories
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs("isolated_objects", exist_ok=True)
    
    print("🔧 YOLO OBJECT ISOLATION + OCR PIPELINE")
    print("This pipeline:")
    print("1. Uses YOLO to detect and isolate objects")
    print("2. Runs OCR on each isolated object")
    print("3. Matches detected text to product classes")
    print("4. Saves results and isolated objects\n")
    
    # Initialize pipeline
    try:
        pipeline = YOLO_OCR_Pipeline(YOLO_WEIGHTS)
    except Exception as e:
        print(f"❌ Pipeline initialization failed: {e}")
        return
    
    # Find all images in ocr directory
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
    ocr_images = []
    
    for ext in image_extensions:
        images = list(Path(IMAGES_FOLDER).glob(f'*{ext}'))
        images.extend(list(Path(IMAGES_FOLDER).glob(f'*{ext.upper()}')))
        ocr_images.extend(images)
    
    # Remove duplicates and sort
    ocr_images = sorted(list(set(ocr_images)))
    print(f"📁 Found {len(ocr_images)} images in '{IMAGES_FOLDER}' folder")
    
    if not ocr_images:
        print(f"❌ No images found in '{IMAGES_FOLDER}' directory!")
        return
    
    # Process each image
    all_results = []
    
    for image_path in ocr_images:
        result = pipeline.isolate_and_process_objects(image_path)
        
        if result:
            # Save annotated result image
            output_path = os.path.join(OUTPUT_DIR, f"result_{os.path.basename(image_path)}")
            cv2.imwrite(output_path, result['annotated_image'])
            
            all_results.append({
                'image': os.path.basename(image_path),
                'result': result
            })
            
            print(f"💾 Saved result: {output_path}")
        
        print("\n" + "="*80)
        print("✅ IMAGE PROCESSING COMPLETE")
        print("="*80)
    
    # Final summary
    if all_results:
        total_objects = sum(r['result']['total_objects'] for r in all_results)
        total_successful_ocr = sum(r['result']['successful_ocr'] for r in all_results)
        total_high_conf = sum(r['result']['high_confidence_matches'] for r in all_results)
        
        print("\n🎯 PIPELINE SUMMARY")
        print("=" * 50)
        print(f"Total images processed: {len(all_results)}")
        print(f"Total objects isolated: {total_objects}")
        print(f"Objects with text detected: {total_successful_ocr}")
        print(f"High-confidence matches: {total_high_conf}")
        print(f"Overall OCR Success Rate: {(total_successful_ocr/total_objects)*100:.1f}%" if total_objects > 0 else "N/A")
        print(f"High Confidence Rate: {(total_high_conf/total_objects)*100:.1f}%" if total_objects > 0 else "N/A")
        
        print(f"\n📁 Results saved in:")
        print(f"  - {OUTPUT_DIR}/ : Annotated result images")
        print(f"  - isolated_objects/ : Individual isolated object images")
    
    print(f"\n🎉 Pipeline completed!")

if __name__ == '__main__':
    freeze_support()
    main()