"""
Test script to validate prediction system functionality
"""
import os
import sys
import json
import numpy as np
from PIL import Image
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def test_predictions():
    """Test the prediction system"""
    print("=" * 60)
    print("PREDICTION SYSTEM TEST")
    print("=" * 60)
    
    tests_passed = 0
    tests_failed = 0
    
    # Test 1: Check if predict_model.py exists and imports correctly
    print("\n[TEST 1] Checking predict_model.py...")
    try:
        from predict_model import (
            load_best_model, 
            predict_from_file, 
            predict_from_sample,
            get_prediction_stats
        )
        print("✓ PASS: predict_model.py imports successful")
        tests_passed += 1
    except ImportError as e:
        print(f"✗ FAIL: predict_model.py import error: {e}")
        tests_failed += 1
        return
    
    # Test 2: Check dataset structure
    print("\n[TEST 2] Checking dataset structure...")
    try:
        test_path = Path("Datasets/test")
        if not test_path.exists():
            print(f"✗ FAIL: Dataset path not found: {test_path}")
            tests_failed += 1
        else:
            classes = ['F', 'M', 'N', 'Q', 'S', 'V']
            missing_classes = []
            for cls in classes:
                cls_path = test_path / cls
                if not cls_path.exists():
                    missing_classes.append(cls)
            
            if missing_classes:
                print(f"✗ FAIL: Missing ECG classes: {missing_classes}")
                tests_failed += 1
            else:
                # Count files
                total_files = 0
                for cls in classes:
                    cls_path = test_path / cls
                    file_count = len(list(cls_path.glob('*')))
                    total_files += file_count
                    print(f"  - Class {cls}: {file_count} samples")
                
                print(f"✓ PASS: Dataset structure verified ({total_files} total test samples)")
                tests_passed += 1
    except Exception as e:
        print(f"✗ FAIL: Dataset check error: {e}")
        tests_failed += 1
    
    # Test 3: Check models directory
    print("\n[TEST 3] Checking models directory...")
    try:
        models_path = Path("models")
        if not models_path.exists():
            print("✗ Note: models/ directory doesn't exist yet (will be created during training)")
            # Don't fail this test
        else:
            h5_files = list(models_path.glob('*.h5'))
            if h5_files:
                print(f"✓ Found {len(h5_files)} trained model(s)")
                for h5_file in h5_files:
                    print(f"  - {h5_file.name} ({h5_file.stat().st_size / (1024*1024):.2f} MB)")
                tests_passed += 1
            else:
                print("⚠ No trained models found yet (train a model first)")
                # Don't fail this test
    except Exception as e:
        print(f"✗ FAIL: Models directory check error: {e}")
        tests_failed += 1
    
    # Test 4: Check app.py routes
    print("\n[TEST 4] Checking app.py routes...")
    try:
        from app import app, user_prediction_upload, user_prediction_fields, user_logs
        print("✓ PASS: All prediction routes imported successfully")
        print("  - user_prediction_upload route exists")
        print("  - user_prediction_fields route exists")
        print("  - user_logs route exists")
        tests_passed += 1
    except ImportError as e:
        print(f"✗ FAIL: Route import error: {e}")
        tests_failed += 1
    
    # Test 5: Check database models
    print("\n[TEST 5] Checking database models...")
    try:
        from models import PredictionLog, TrainingPerformance, User
        print("✓ PASS: Database models imported")
        print("  - User model: OK")
        print("  - TrainingPerformance model: OK")
        print("  - PredictionLog model: OK")
        tests_passed += 1
    except ImportError as e:
        print(f"✗ FAIL: Database model import error: {e}")
        tests_failed += 1
    
    # Test 6: Check template files
    print("\n[TEST 6] Checking template files...")
    try:
        templates_path = Path("templates/User")
        required_templates = [
            "prediction_upload.html",
            "prediction_fields.html",
            "logs.html"
        ]
        
        missing_templates = []
        for template in required_templates:
            template_path = templates_path / template
            if not template_path.exists():
                missing_templates.append(template)
        
        if missing_templates:
            print(f"✗ FAIL: Missing templates: {missing_templates}")
            tests_failed += 1
        else:
            print("✓ PASS: All prediction templates found")
            for template in required_templates:
                template_path = templates_path / template
                size = template_path.stat().st_size
                print(f"  - {template} ({size} bytes)")
            tests_passed += 1
    except Exception as e:
        print(f"✗ FAIL: Template check error: {e}")
        tests_failed += 1
    
    # Test 7: Validate template content
    print("\n[TEST 7] Validating template content...")
    try:
        templates_to_check = {
            "templates/User/prediction_upload.html": ["graph_data", "class_probs", "barChart", "pieChart"],
            "templates/User/prediction_fields.html": ["class_probs", "barChart", "confidenceChart", "correct"],
            "templates/User/logs.html": ["stats", "class_distribution", "confidence_trend", "classDistributionChart"]
        }
        
        all_valid = True
        for template_path, required_content in templates_to_check.items():
            path_obj = Path(template_path)
            if path_obj.exists():
                content = path_obj.read_text()
                missing_content = []
                for req in required_content:
                    if req not in content:
                        missing_content.append(req)
                
                if missing_content:
                    print(f"  ✗ {template_path}: missing {missing_content}")
                    all_valid = False
                else:
                    print(f"  ✓ {template_path}: OK")
        
        if all_valid:
            print("✓ PASS: All templates have required content")
            tests_passed += 1
        else:
            print("✗ FAIL: Some templates missing content")
            tests_failed += 1
    except Exception as e:
        print(f"✗ FAIL: Template validation error: {e}")
        tests_failed += 1
    
    # Summary
    print("\n" + "=" * 60)
    print(f"RESULTS: {tests_passed} passed, {tests_failed} failed")
    print("=" * 60)
    
    if tests_failed == 0:
        print("\n✓ All tests passed! Prediction system is ready.")
        print("\nNext steps:")
        print("1. Train a model via Admin > Train Model")
        print("2. Upload ECG data via User > Prediction > Upload")
        print("3. Test with samples via User > Prediction > Sample")
        print("4. View prediction history via User > Logs")
    else:
        print(f"\n✗ {tests_failed} test(s) failed. Please review the errors above.")
    
    return tests_failed == 0

if __name__ == "__main__":
    success = test_predictions()
    sys.exit(0 if success else 1)
