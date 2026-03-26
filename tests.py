"""
Standalone ECG prediction testing script
Provides single image, batch, and integration testing capabilities

Usage Examples:
    python tests.py --model model_1dcnn.h5 --image test.png
    python tests.py --model model_1dcnn.h5 --batch Datasets/test/N/
    python tests.py --integration  (test Flask app integration)
"""

import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import argparse
import os
from pathlib import Path
import json

# Class mapping used in training
CLASSES = {0: 'N', 1: 'S', 2: 'V', 3: 'F', 4: 'Q', 5: 'M'}
CLASSES_REVERSE = {v: k for k, v in CLASSES.items()}

def preprocess_image(img_path, target_size=(128, 128)):
    """
    Preprocess ECG image for model input
    
    Args:
        img_path (str): Path to image file
        target_size (tuple): Target size for resizing (default: 128x128)
    
    Returns:
        np.ndarray: Preprocessed image of shape (1, 128, 128, 1)
    
    Raises:
        ValueError: If image cannot be read
    """
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        raise ValueError(f"Image not found or unreadable: {img_path}")

    img = cv2.resize(img, target_size)
    img = img / 255.0
    img = np.expand_dims(img, axis=-1)     # (128,128,1)
    img = np.expand_dims(img, axis=0)      # (1,128,128,1)
    return img

def predict_image(model_path, img_path, verbose=True):
    """
    Make prediction on a single ECG image
    
    Args:
        model_path (str): Path to trained .h5 model
        img_path (str): Path to test image
        verbose (bool): Print detailed results (default: True)
    
    Returns:
        dict: Prediction results with keys:
              - predicted_class (str): Predicted ECG class
              - confidence (float): Confidence score (0-1)
              - class_id (int): Class ID (0-5)
              - all_probabilities (dict): Probabilities for all classes
    """
    try:
        if verbose:
            print(f"\nLoading model: {model_path}")
        
        model = keras.models.load_model(model_path)

        if verbose:
            print(f"Preprocessing: {img_path}")
        
        img = preprocess_image(img_path)

        if verbose:
            print(f"Running inference...")
        
        preds = model.predict(img, verbose=0)
        class_id = np.argmax(preds)
        confidence = preds[0][class_id]
        
        # Get all class probabilities
        all_probs = {CLASSES[i]: float(preds[0][i]) for i in range(len(CLASSES))}

        if verbose:
            print(f"\nPrediction Result:")
            print(f"Class: {CLASSES[class_id]} (index={class_id})")
            print(f"Confidence: {confidence:.4f} ({confidence*100:.2f}%)")
            print(f"\nAll Class Probabilities:")
            for cls_name in sorted(all_probs.keys()):
                prob = all_probs[cls_name]
                bar_length = int(prob * 25)
                bar = '█' * bar_length + '░' * (25 - bar_length)
                print(f"  {cls_name}: {bar} {prob:.4f}")
        
        return {
            'predicted_class': CLASSES[class_id],
            'confidence': float(confidence),
            'class_id': int(class_id),
            'all_probabilities': all_probs
        }
    
    except Exception as e:
        print(f"✗ Error: {str(e)}")
        return None

def batch_predict(model_path, image_folder):
    """
    Make predictions on all images in a folder
    
    Args:
        model_path (str): Path to trained .h5 model
        image_folder (str): Path to folder containing images
    
    Returns:
        list: List of prediction results
    """
    results = []
    image_path = Path(image_folder)
    
    if not image_path.exists():
        print(f"✗ Folder not found: {image_folder}")
        return results
    
    # Find all image files
    image_files = list(image_path.glob('*.png')) + \
                  list(image_path.glob('*.jpg')) + \
                  list(image_path.glob('*.jpeg'))
    
    if not image_files:
        print(f"✗ No image files found in: {image_folder}")
        return results
    
    print(f"\nFound {len(image_files)} images. Processing...\n")
    
    for idx, img_file in enumerate(image_files, 1):
        print(f"[{idx}/{len(image_files)}] {img_file.name}", end=" ... ")
        result = predict_image(model_path, str(img_file), verbose=False)
        if result:
            result['image_path'] = str(img_file)
            results.append(result)
            print(f"✓ {result['predicted_class']} ({result['confidence']:.2%})")
    
    return results

def test_flask_integration():
    """Test that Flask app can call tests.py functions"""
    try:
        from app import app, user_prediction_upload, user_prediction_fields
        from predict_model import predict_from_file
        
        print("\n" + "="*60)
        print("FLASK APP INTEGRATION TEST")
        print("="*60)
        
        print("✓ Flask app imports successfully")
        print("✓ user_prediction_upload route loaded")
        print("✓ user_prediction_fields route loaded")
        print("✓ predict_from_file function available")
        
        print("\n✓ Integration test PASSED")
        return True
    
    except Exception as e:
        print(f"\n✗ Integration test FAILED: {str(e)}")
        return False

def main():
    """Command-line interface for ECG prediction testing"""
    parser = argparse.ArgumentParser(
        description='ECG Image Prediction Testing Tool',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single image prediction
  python tests.py --model model_1dcnn.h5 --image test.png
  
  # Batch prediction
  python tests.py --model model_1dcnn.h5 --batch Datasets/test/N/
  
  # Integration test
  python tests.py --integration
        """
    )
    
    parser.add_argument('--model', '-m', help='Path to .h5 model file')
    parser.add_argument('--image', '-i', help='Path to single image file')
    parser.add_argument('--batch', '-b', help='Path to folder for batch predictions')
    parser.add_argument('--integration', '-t', action='store_true', help='Test Flask integration')
    
    args = parser.parse_args()
    
    if args.integration:
        # Integration test
        test_flask_integration()
    
    elif args.model and args.image:
        # Single image prediction
        result = predict_image(args.model, args.image)
    
    elif args.model and args.batch:
        # Batch prediction
        results = batch_predict(args.model, args.batch)
        
        if results:
            print(f"\n{'='*60}")
            print(f"BATCH SUMMARY")
            print(f"{'='*60}")
            print(f"Total predictions: {len(results)}")
            
            # Statistics
            class_counts = {}
            total_confidence = 0
            
            for result in results:
                cls = result['predicted_class']
                class_counts[cls] = class_counts.get(cls, 0) + 1
                total_confidence += result['confidence']
            
            avg_confidence = total_confidence / len(results)
            print(f"Average confidence: {avg_confidence:.2%}")
            
            print(f"\nClass Distribution:")
            for cls in sorted(class_counts.keys()):
                count = class_counts[cls]
                percent = (count / len(results)) * 100
                print(f"  {cls}: {count} ({percent:.1f}%)")
            
            print(f"{'='*60}\n")
    
    else:
        print("Usage: python tests.py [--model MODEL_PATH] [--image IMAGE_PATH | --batch FOLDER_PATH] [--integration]")
        print("\nRun 'python tests.py -h' for help")

if __name__ == "__main__":
    main()
