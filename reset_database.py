#!/usr/bin/env python
"""
Database Reset Script
Safely resets the database and recreates all tables with proper schema.
"""

import os
import sys
from pathlib import Path

def reset_database():
    """Reset database files and recreate schema."""
    
    print("\n" + "="*70)
    print("DATABASE RESET SCRIPT")
    print("="*70 + "\n")
    
    # Find and delete database files
    db_files = [
        'database.db',
        'instance/database.db'
    ]
    
    deleted_count = 0
    for db_file in db_files:
        if Path(db_file).exists():
            try:
                os.remove(db_file)
                print(f"✅ Deleted: {db_file}")
                deleted_count += 1
            except Exception as e:
                print(f"❌ Failed to delete {db_file}: {str(e)}")
        else:
            print(f"⏭️  Not found: {db_file}")
    
    if deleted_count == 0:
        print("\n⚠️  No database files found to delete.")
        print("   (This is OK if starting fresh)")
    else:
        print(f"\n✅ Deleted {deleted_count} database file(s)")
    
    # Import and reinitialize
    print("\n" + "-"*70)
    print("Reinitializing Flask app and database...")
    print("-"*70 + "\n")
    
    try:
        from app import app, db
        
        with app.app_context():
            print("Creating all tables with new schema...")
            db.create_all()
            print("✅ Database schema created successfully")
            
            # Verify tables
            from sqlalchemy import inspect
            inspector = inspect(db.engine)
            tables = inspector.get_table_names()
            
            print(f"\n📊 Database tables created:")
            for table in tables:
                columns = [col['name'] for col in inspector.get_columns(table)]
                print(f"  • {table}: {len(columns)} columns")
            
            # Check TrainingPerformance columns
            if 'training_performance' in tables:
                perf_columns = [col['name'] for col in inspector.get_columns('training_performance')]
                expected = [
                    'id', 'model_name', 'accuracy', 'loss', 'f1_score',
                    'precision', 'recall', 'model_path', 'report_path',
                    'epochs', 'batch_size', 'train_samples', 'test_samples', 'timestamp'
                ]
                
                missing = [col for col in expected if col not in perf_columns]
                if missing:
                    print(f"\n⚠️  Missing columns in training_performance: {missing}")
                    return False
                else:
                    print(f"\n✅ All required columns present in training_performance")
        
        print("\n" + "="*70)
        print("✅ DATABASE RESET SUCCESSFUL")
        print("="*70)
        print("\nNext steps:")
        print("1. Run: python app.py")
        print("2. Login with: admin / admin123")
        print("3. Proceed with training")
        print("\n")
        
        return True
        
    except Exception as e:
        print(f"\n❌ ERROR during reinitialization: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == '__main__':
    success = reset_database()
    sys.exit(0 if success else 1)
