import os
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from datetime import datetime
import json

# ECG Classes
CLASSES = {'N': 0, 'S': 1, 'V': 2, 'F': 3, 'Q': 4, 'M': 5}
CLASS_LABELS = {v: k for k, v in CLASSES.items()}

def load_dataset(dataset_path, subset='train', target_size=(128, 128)):
    """Load ECG images from dataset folders."""
    images = []
    labels = []
    class_count = {cls: 0 for cls in CLASSES.keys()}
    
    subset_path = os.path.join(dataset_path, subset)
    
    for class_name in CLASSES.keys():
        class_path = os.path.join(subset_path, class_name)
        if not os.path.exists(class_path):
            print(f"Warning: {class_path} not found")
            continue
            
        image_files = [f for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        for img_file in image_files[:500]:  # Limit to 500 per class for faster processing
            try:
                img_path = os.path.join(class_path, img_file)
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                
                if img is None:
                    continue
                    
                img = cv2.resize(img, target_size)
                img = img / 255.0  # Normalize
                
                images.append(img)
                labels.append(CLASSES[class_name])
                class_count[class_name] += 1
                
            except Exception as e:
                print(f"Error loading {img_file}: {e}")
                continue
    
    images = np.array(images)
    labels = np.array(labels)
    
    # Add channel dimension if needed
    if len(images.shape) == 3:
        images = np.expand_dims(images, axis=-1)
    
    print(f"Loaded {subset} dataset: {images.shape}")
    print(f"Class distribution: {class_count}")
    
    return images, labels, class_count

def build_1d_cnn_model(input_shape, num_classes):
    """Build 1D CNN model from scratch."""
    model = models.Sequential([
        layers.Input(shape=input_shape),
        
        # Flatten 2D image to 1D
        layers.Flatten(),
        layers.Reshape((-1, 1)),
        
        # 1D Convolutional blocks
        layers.Conv1D(64, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Dropout(0.2),
        
        layers.Conv1D(128, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Dropout(0.2),
        
        layers.Conv1D(256, 3, padding='same', activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling1D(2),
        layers.Dropout(0.3),
        
        layers.GlobalAveragePooling1D(),
        
        # Dense layers
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

def build_resnet_model(input_shape, num_classes):
    """Build ResNet-50 Transfer Learning model."""
    base_model = keras.applications.ResNet50(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze base model
    base_model.trainable = False
    
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

def build_vgg_model(input_shape, num_classes):
    """Build VGG-16 Transfer Learning model."""
    base_model = keras.applications.VGG16(
        input_shape=input_shape,
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze base model
    base_model.trainable = False
    
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.2),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

def build_autoencoder_model(input_shape, num_classes):
    """Build Autoencoder with interpretable latent space."""
    flatten_size = np.prod(input_shape)
    latent_dim = 32
    
    # Encoder
    encoder_input = layers.Input(shape=input_shape)
    x = layers.Flatten()(encoder_input)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dense(128, activation='relu')(x)
    encoded = layers.Dense(latent_dim, activation='relu', name='latent')(x)
    
    # Decoder
    x = layers.Dense(128, activation='relu')(encoded)
    x = layers.Dense(256, activation='relu')(x)
    decoded = layers.Dense(flatten_size, activation='sigmoid')(x)
    decoded = layers.Reshape(input_shape)(decoded)
    
    # Autoencoder
    autoencoder = models.Model(encoder_input, decoded)
    
    # Classification head
    x = layers.Dense(128, activation='relu')(encoded)
    x = layers.Dropout(0.2)(x)
    classification_output = layers.Dense(num_classes, activation='softmax')(x)
    
    classifier = models.Model(encoder_input, classification_output)
    
    return classifier, autoencoder

def train_model(algorithm, dataset_path, epochs=50, batch_size=32):
    """Train model based on selected algorithm."""
    
    print(f"\n{'='*60}")
    print(f"Starting training with algorithm: {algorithm}")
    print(f"{'='*60}\n")
    
    # Load datasets
    print("Loading training dataset...")
    X_train, y_train, train_classes = load_dataset(dataset_path, subset='train', target_size=(128, 128))
    
    print("Loading test dataset...")
    X_test, y_test, test_classes = load_dataset(dataset_path, subset='test', target_size=(128, 128))
    
    # Prepare for ResNet/VGG (need 3 channels)
    if algorithm in ['ResNet-50 (Transfer Learning)', 'VGG-16 (Transfer Learning)']:
        if X_train.shape[-1] == 1:
            X_train = np.repeat(X_train, 3, axis=-1)
            X_test = np.repeat(X_test, 3, axis=-1)
    
    input_shape = X_train.shape[1:]
    num_classes = len(CLASSES)
    
    # Convert labels to one-hot
    y_train_cat = keras.utils.to_categorical(y_train, num_classes)
    y_test_cat = keras.utils.to_categorical(y_test, num_classes)
    
    # Build model
    print(f"Building {algorithm} model...")
    if algorithm == '1D-CNN (Scratch)':
        model = build_1d_cnn_model(input_shape, num_classes)
    elif algorithm == 'ResNet-50 (Transfer Learning)':
        model = build_resnet_model(input_shape, num_classes)
    elif algorithm == 'VGG-16 (Transfer Learning)':
        model = build_vgg_model(input_shape, num_classes)
    elif algorithm == 'Autoencoder (Interpretable)':
        model, _ = build_autoencoder_model(input_shape, num_classes)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    
    # Compile model
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
    )
    
    print(f"Model summary:")
    model.summary()
    
    # Train model
    print(f"\nTraining model for {epochs} epochs...")
    history = model.fit(
        X_train, y_train_cat,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        verbose=1
    )
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_loss, test_accuracy, test_precision, test_recall = model.evaluate(
        X_test, y_test_cat,
        verbose=0
    )
    
    # Make predictions
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # Calculate metrics
    f1 = f1_score(y_test, y_pred, average='weighted')
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Per-class metrics
    per_class_metrics = {}
    for class_idx, class_name in CLASS_LABELS.items():
        class_indices = y_test == class_idx
        if class_indices.sum() > 0:
            per_class_metrics[class_name] = {
                'precision': precision_score(y_test[class_indices], y_pred[class_indices], average='binary' if num_classes == 2 else 'weighted', zero_division=0),
                'recall': recall_score(y_test[class_indices], y_pred[class_indices], average='binary' if num_classes == 2 else 'weighted', zero_division=0),
                'f1': f1_score(y_test[class_indices], y_pred[class_indices], average='binary' if num_classes == 2 else 'weighted', zero_division=0),
                'samples': int(class_indices.sum())
            }
    
    # Results dictionary
    results = {
        'algorithm': algorithm,
        'timestamp': datetime.now().isoformat(),
        'epochs': epochs,
        'batch_size': batch_size,
        'train_samples': len(X_train),
        'test_samples': len(X_test),
        'accuracy': float(test_accuracy),
        'loss': float(test_loss),
        'precision': float(precision),
        'recall': float(recall),
        'f1_score': float(f1),
        'per_class_metrics': per_class_metrics,
        'confusion_matrix': cm.tolist(),
        'training_history': {
            'loss': [float(x) for x in history.history['loss']],
            'accuracy': [float(x) for x in history.history['accuracy']],
            'val_loss': [float(x) for x in history.history['val_loss']],
            'val_accuracy': [float(x) for x in history.history['val_accuracy']]
        }
    }
    
    return model, results

def save_model_and_report(model, results, model_filename='model.h5'):
    """Save model and generate performance report."""
    
    # Save model
    model.save(model_filename)
    print(f"\nModel saved to {model_filename}")
    
    # Save report as JSON
    report_filename = model_filename.replace('.h5', '_report.json')
    with open(report_filename, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"Report saved to {report_filename}")
    
    # Generate text report
    text_report = f"""
{'='*70}
ECG CLASSIFICATION MODEL - TRAINING REPORT
{'='*70}

Algorithm: {results['algorithm']}
Timestamp: {results['timestamp']}

TRAINING CONFIGURATION
{'-'*70}
Epochs: {results['epochs']}
Batch Size: {results['batch_size']}
Train Samples: {results['train_samples']}
Test Samples: {results['test_samples']}

OVERALL PERFORMANCE METRICS
{'-'*70}
Accuracy:   {results['accuracy']:.4f}
Loss:       {results['loss']:.4f}
Precision:  {results['precision']:.4f}
Recall:     {results['recall']:.4f}
F1-Score:   {results['f1_score']:.4f}

PER-CLASS PERFORMANCE
{'-'*70}
"""
    
    for class_name, metrics in results['per_class_metrics'].items():
        text_report += f"""
Class {class_name}:
  Precision: {metrics['precision']:.4f}
  Recall:    {metrics['recall']:.4f}
  F1-Score:  {metrics['f1']:.4f}
  Samples:   {metrics['samples']}
"""
    
    text_report += f"""
{'='*70}
"""
    
    text_report_filename = model_filename.replace('.h5', '_report.txt')
    with open(text_report_filename, 'w') as f:
        f.write(text_report)
    print(f"Text report saved to {text_report_filename}")
    
    return report_filename, text_report_filename

if __name__ == '__main__':
    dataset_path = './Datasets'
    
    # Train 1D-CNN model
    model, results = train_model('1D-CNN (Scratch)', dataset_path, epochs=10)
    save_model_and_report(model, results, 'model_1dcnn.h5')
