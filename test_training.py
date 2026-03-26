#!/usr/bin/env python
"""
Quick test script to verify the training system works correctly.
Run from command line: python test_training.py
"""

import os
import sys
import numpy as np
from pathlib import Path

def check_dataset():
    """Verify dataset structure."""
    print("\n" + "="*70)
    print("CHECKING DATASET STRUCTURE")
    print("="*70)
    
    dataset_path = Path('./Datasets')
    if not dataset_path.exists():
        print("❌ ERROR: Datasets folder not found!")
        return False
    
    classes = ['N', 'S', 'V', 'F', 'Q', 'M']
    subsets = ['train', 'test']
    
    all_good = True
    for subset in subsets:
        print(f"\n{subset.upper()} Set:")
        subset_path = dataset_path / subset
        
        if not subset_path.exists():
            print(f"  ❌ Missing: {subset}/ folder")
            all_good = False
            continue
        
        for cls in classes:
            class_path = subset_path / cls
            if class_path.exists():
                image_count = len(list(class_path.glob('*.png'))) + len(list(class_path.glob('*.jpg')))
                status = "✅" if image_count > 0 else "⚠️"
                print(f"  {status} Class {cls}: {image_count} images")
            else:
                print(f"  ❌ Missing: {cls}/ folder")
                all_good = False
    
    return all_good

def check_imports():
    """Verify required packages."""
    print("\n" + "="*70)
    print("CHECKING REQUIRED PACKAGES")
    print("="*70 + "\n")
    
    packages = {
        'tensorflow': 'TensorFlow',
        'cv2': 'OpenCV',
        'numpy': 'NumPy',
        'pandas': 'Pandas',
        'flask': 'Flask',
        'flask_login': 'Flask-Login',
        'flask_sqlalchemy': 'Flask-SQLAlchemy',
        'sklearn': 'Scikit-Learn'
    }
    
    all_good = True
    for package, name in packages.items():
        try:
            __import__(package)
            print(f"✅ {name}")
        except ImportError:
            print(f"❌ {name} - NOT INSTALLED")
            all_good = False
    
    return all_good

def check_files():
    """Verify required files exist."""
    print("\n" + "="*70)
    print("CHECKING REQUIRED FILES")
    print("="*70 + "\n")
    
    files = [
        'app.py',
        'models.py',
        'train_model.py',
        'templates/base.html',
        'templates/Admin/train.html',
        'templates/Admin/reports.html'
    ]
    
    all_good = True
    for file_path in files:
        if Path(file_path).exists():
            size = Path(file_path).stat().st_size
            print(f"✅ {file_path} ({size} bytes)")
        else:
            print(f"❌ {file_path} - NOT FOUND")
            all_good = False
    
    return all_good

def check_models_folder():
    """Create models folder if needed."""
    print("\n" + "="*70)
    print("CHECKING MODELS FOLDER")
    print("="*70 + "\n")
    
    models_path = Path('./models')
    if not models_path.exists():
        print("Creating ./models folder...")
        models_path.mkdir(parents=True, exist_ok=True)
        print("✅ Models folder created")
    else:
        print("✅ Models folder exists")
    
    return True

def test_train_model_import():
    """Test if train_model.py can be imported."""
    print("\n" + "="*70)
    print("TESTING TRAIN_MODEL MODULE")
    print("="*70 + "\n")
    
    try:
        from train_model import (
            load_dataset, 
            build_1d_cnn_model,
            build_resnet_model,
            build_vgg_model,
            train_model,
            save_model_and_report,
            CLASSES
        )
        print("✅ All functions imported successfully")
        print(f"✅ Classes defined: {list(CLASSES.keys())}")
        return True
    except Exception as e:
        print(f"❌ Import error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all checks."""
    print("\n")
    print("╔" + "="*68 + "╗")
    print("║" + " "*15 + "ECG CLASSIFICATION TRAINING SYSTEM TEST" + " "*14 + "║")
    print("╚" + "="*68 + "╝")
    
    results = []
    
    # Run checks
    results.append(("Dataset Structure", check_dataset()))
    results.append(("Required Packages", check_imports()))
    results.append(("Required Files", check_files()))
    results.append(("Models Folder", check_models_folder()))
    results.append(("Train Model Module", test_train_model_import()))
    
    # Summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70 + "\n")
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status}: {test_name}")
    
    print(f"\n{passed}/{total} checks passed\n")
    
    if passed == total:
        print("🎉 All checks passed! System is ready for training.")
        print("\nNext steps:")
        print("1. Run: python app.py")
        print("2. Go to: http://localhost:5000")
        print("3. Login with admin/admin123")
        print("4. Navigate to: Admin Dashboard → Train")
        print("5. Select algorithm and click 'Start Training'")
        print("\n")
        return 0
    else:
        print("⚠️  Some checks failed. Please fix the issues above.")
        print("\nCommon fixes:")
        print("- Install packages: pip install tensorflow opencv-python scikit-learn")
        print("- Ensure dataset folders exist in Datasets/")
        print("\n")
        return 1

if __name__ == '__main__':
    sys.exit(main())
