"""
Prediction Module - Load trained H5 models and make predictions
"""

import os
import cv2
import numpy as np
import tensorflow as tf
from pathlib import Path
from datetime import datetime

# ECG Classes
CLASSES = {'N': 0, 'S': 1, 'V': 2, 'F': 3, 'Q': 4, 'M': 5}
CLASS_LABELS = {v: k for k, v in CLASSES.items()}

def load_best_model(models_folder='./models'):
    """Load the best trained model from models folder."""
    try:
        model_files = list(Path(models_folder).glob('*.h5'))
        if not model_files:
            return None, "No trained models found"
        
        # Get the most recently modified model
        best_model = max(model_files, key=os.path.getctime)
        model = tf.keras.models.load_model(str(best_model))
        
        return model, str(best_model)
    except Exception as e:
        return None, f"Error loading model: {str(e)}"

def predict_from_file(file_path, model=None, target_size=(128, 128)):
    """Make prediction on a single image file."""
    try:
        if model is None:
            model, error = load_best_model()
            if model is None:
                return None, error
        
        # Read image
        img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None, f"Failed to read image: {file_path}"
        
        # Preprocess
        img = cv2.resize(img, target_size)
        img = img / 255.0  # Normalize
        img = np.expand_dims(img, axis=0)  # Add batch dimension
        img = np.expand_dims(img, axis=-1)  # Add channel dimension
        
        # Predict
        predictions = model.predict(img, verbose=0)
        confidence = np.max(predictions[0])
        predicted_class_idx = np.argmax(predictions[0])
        predicted_class = CLASS_LABELS[predicted_class_idx]
        
        # Get all class probabilities
        class_probs = {}
        for class_idx, class_name in CLASS_LABELS.items():
            class_probs[class_name] = float(predictions[0][class_idx])
        
        result = {
            'predicted_class': predicted_class,
            'confidence': float(confidence),
            'class_probabilities': class_probs,
            'all_predictions': predictions[0].tolist()
        }
        
        return result, None
        
    except Exception as e:
        return None, f"Error during prediction: {str(e)}"

def predict_from_sample(sample_no, dataset_path='./Datasets/test', model=None, target_size=(128, 128)):
    """Make prediction on a sample from dataset."""
    try:
        if model is None:
            model, error = load_best_model()
            if model is None:
                return None, error
        
        # Find image for sample number
        sample_found = False
        img_path = None
        
        for class_folder in CLASSES.keys():
            class_path = os.path.join(dataset_path, class_folder)
            if not os.path.exists(class_path):
                continue
            
            images = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            images.sort()
            
            if sample_no < len(images):
                img_path = os.path.join(class_path, images[sample_no])
                actual_class = class_folder
                sample_found = True
                break
            else:
                sample_no -= len(images)
        
        if not sample_found:
            return None, f"Sample number {sample_no} not found in dataset"
        
        # Read and predict
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None, f"Failed to read sample image"
        
        img = cv2.resize(img, target_size)
        img = img / 255.0
        img = np.expand_dims(img, axis=0)
        img = np.expand_dims(img, axis=-1)
        
        predictions = model.predict(img, verbose=0)
        confidence = np.max(predictions[0])
        predicted_class_idx = np.argmax(predictions[0])
        predicted_class = CLASS_LABELS[predicted_class_idx]
        
        # Get all class probabilities
        class_probs = {}
        for class_idx, class_name in CLASS_LABELS.items():
            class_probs[class_name] = float(predictions[0][class_idx])
        
        result = {
            'sample_no': sample_no,
            'actual_class': actual_class,
            'predicted_class': predicted_class,
            'confidence': float(confidence),
            'correct': actual_class == predicted_class,
            'class_probabilities': class_probs,
            'all_predictions': predictions[0].tolist()
        }
        
        return result, None
        
    except Exception as e:
        return None, f"Error during prediction: {str(e)}"

def predict_batch(folder_path, model=None):
    """Make predictions on multiple images in a folder."""
    try:
        if model is None:
            model, error = load_best_model()
            if model is None:
                return None, error
        
        results = []
        
        if os.path.isdir(folder_path):
            # Folder of images
            images = [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        else:
            return None, "Invalid folder path"
        
        for img_file in images:
            try:
                img_path = os.path.join(folder_path, img_file)
                result, error = predict_from_file(img_path, model)
                if result:
                    result['filename'] = img_file
                    results.append(result)
            except:
                pass
        
        if not results:
            return None, "No predictions generated"
        
        return results, None
        
    except Exception as e:
        return None, f"Error during batch prediction: {str(e)}"

def get_prediction_stats(predictions_list):
    """Calculate statistics from multiple predictions."""
    if not predictions_list:
        return None
    
    classes = ['N', 'S', 'V', 'F', 'Q', 'M']
    class_counts = {cls: 0 for cls in classes}
    confidences = []
    
    for pred in predictions_list:
        if 'predicted_class' in pred:
            class_counts[pred['predicted_class']] += 1
        confidences.append(pred.get('confidence', 0))
    
    stats = {
        'total_predictions': len(predictions_list),
        'class_distribution': class_counts,
        'average_confidence': np.mean(confidences) if confidences else 0,
        'min_confidence': np.min(confidences) if confidences else 0,
        'max_confidence': np.max(confidences) if confidences else 0
    }
    
    return stats

def save_prediction_report(predictions, output_file):
    """Save predictions to a report file."""
    try:
        import json
        
        report = {
            'timestamp': datetime.now().isoformat(),
            'predictions': predictions,
            'stats': get_prediction_stats(predictions) if isinstance(predictions, list) else None
        }
        
        with open(output_file, 'w') as f:
            json.dump(report, f, indent=4)
        
        return output_file, None
    except Exception as e:
        return None, f"Error saving report: {str(e)}"

if __name__ == '__main__':
    # Test prediction
    model, error = load_best_model()
    if model:
        print("✓ Model loaded successfully")
    else:
        print(f"✗ {error}")
