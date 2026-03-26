import os
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash, session, jsonify, send_file
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from models import db, User, TrainingPerformance, PredictionLog
from werkzeug.utils import secure_filename
import tensorflow as tf
from train_model import train_model, save_model_and_report
from predict_model import load_best_model, predict_from_file, predict_from_sample, get_prediction_stats
import json
from threading import Thread
import traceback
import cv2

app = Flask(__name__)
app.config['SECRET_KEY'] = 'your_secret_key_here'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MODELS_FOLDER'] = 'models'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['MODELS_FOLDER'], exist_ok=True)

db.init_app(app)
login_manager = LoginManager()
login_manager.login_view = 'login'
login_manager.init_app(app)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Initialize Database
with app.app_context():
    db.create_all()
    
    # Add missing columns if they don't exist (for existing databases)
    try:
        from sqlalchemy import inspect
        inspector = inspect(db.engine)
        columns = [column.name for column in inspector.get_columns('training_performance')]
        
        # Check for missing columns and add them
        missing_columns = ['precision', 'recall', 'model_path', 'report_path', 'epochs', 'batch_size', 'train_samples', 'test_samples']
        for col in missing_columns:
            if col not in columns:
                with db.engine.connect() as conn:
                    if col in ['precision', 'recall', 'epochs', 'batch_size', 'train_samples', 'test_samples']:
                        conn.execute(f"ALTER TABLE training_performance ADD COLUMN {col} FLOAT DEFAULT 0.0" if col in ['precision', 'recall'] else f"ALTER TABLE training_performance ADD COLUMN {col} INTEGER DEFAULT 0")
                    else:
                        conn.execute(f"ALTER TABLE training_performance ADD COLUMN {col} VARCHAR(300) DEFAULT NULL")
                    conn.commit()
                    print(f"✓ Added column: {col}")
    except Exception as e:
        print(f"Database migration info: {str(e)}")
    
    # Create default admin if not exists
    if not User.query.filter_by(username='admin').first():
        admin = User(
            username='admin',
            email='admin@example.com',
            password=generate_password_hash('admin123'),
            role='admin'
        )
        db.session.add(admin)
        db.session.commit()
        print("✓ Default admin created")

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password, password):
            login_user(user)
            if user.role == 'admin':
                return redirect(url_for('admin_dashboard'))
            return redirect(url_for('user_dashboard'))
        flash('Invalid username or password')
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        email = request.form.get('email')
        password = request.form.get('password')
        phone = request.form.get('phone')
        gender = request.form.get('gender')
        address = request.form.get('address')
        
        if User.query.filter_by(username=username).first():
            flash('Username already exists')
            return redirect(url_for('register'))
            
        new_user = User(
            username=username,
            email=email,
            password=generate_password_hash(password),
            phone=phone,
            gender=gender,
            address=address
        )
        db.session.add(new_user)
        db.session.commit()
        flash('Registration successful')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('index'))

# Admin Routes
@app.route('/admin/dashboard')
@login_required
def admin_dashboard():
    if current_user.role != 'admin':
        return redirect(url_for('index'))
    try:
        performances = TrainingPerformance.query.all()
        # Mock some graph data
        labels = [p.model_name for p in performances] if performances else ["No models trained yet"]
        accuracies = [p.accuracy for p in performances] if performances else [0]
    except Exception as e:
        print(f"Dashboard error: {str(e)}")
        labels = ["Error loading models"]
        accuracies = [0]
    return render_template('Admin/home.html', labels=labels, accuracies=accuracies)

@app.route('/admin/upload', methods=['GET', 'POST'])
@login_required
def admin_upload():
    if current_user.role != 'admin': return redirect(url_for('index'))
    if request.method == 'POST':
        file = request.files.get('dataset')
        if file:
            filename = secure_filename(file.filename)
            file.save(os.path.join(app.config['UPLOAD_FOLDER'], filename))
            flash('Dataset uploaded successfully')
    return render_template('Admin/upload.html')

@app.route('/admin/train', methods=['GET', 'POST'])
@login_required
def admin_train():
    if current_user.role != 'admin': return redirect(url_for('index'))
    if request.method == 'POST':
        algo = request.form.get('algorithm')
        epochs = int(request.form.get('epochs', 50))
        batch_size = int(request.form.get('batch_size', 32))
        
        try:
            # Train model (this runs asynchronously)
            def run_training():
                try:
                    dataset_path = './Datasets'
                    model, results = train_model(algo, dataset_path, epochs=epochs, batch_size=batch_size)
                    
                    # Save model
                    model_filename = os.path.join(app.config['MODELS_FOLDER'], f"{algo.replace(' ', '_')}_{len(TrainingPerformance.query.all())}.h5")
                    report_filename, text_report = save_model_and_report(model, results, model_filename)
                    
                    # Save performance to database
                    new_perf = TrainingPerformance(
                        model_name=algo,
                        accuracy=results['accuracy'],
                        loss=results['loss'],
                        f1_score=results['f1_score'],
                        model_path=model_filename,
                        report_path=report_filename,
                        epochs=epochs,
                        batch_size=batch_size,
                        train_samples=results['train_samples'],
                        test_samples=results['test_samples']
                    )
                    db.session.add(new_perf)
                    db.session.commit()
                    
                    print(f"✓ Training completed successfully for {algo}")
                    
                except Exception as e:
                    print(f"✗ Training failed: {str(e)}")
                    traceback.print_exc()
            
            # Start training in background thread
            train_thread = Thread(target=run_training)
            train_thread.daemon = True
            train_thread.start()
            
            flash(f'Training started for {algo}. This may take a while. Check the Reports page for updates.')
            
        except Exception as e:
            flash(f'Error starting training: {str(e)}')
            
    return render_template('Admin/train.html')

@app.route('/admin/monitor')
@login_required
def admin_monitor():
    if current_user.role != 'admin': return redirect(url_for('index'))
    # Mock GPU data
    gpu_data = {
        'usage': 45,
        'memory': 2048,
        'temp': 65,
        'tasks': ['Training 1D-CNN', 'Data Normalization']
    }
    return render_template('Admin/monitor.html', gpu=gpu_data)

@app.route('/admin/reports')
@login_required
def admin_reports():
    if current_user.role != 'admin': return redirect(url_for('index'))
    performances = TrainingPerformance.query.all()
    reports_data = []
    
    for perf in performances:
        report_info = {
            'id': perf.id,
            'model_name': perf.model_name,
            'timestamp': perf.timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            'accuracy': f"{perf.accuracy:.4f}",
            'loss': f"{perf.loss:.4f}",
            'f1_score': f"{perf.f1_score:.4f}",
            'precision': f"{perf.precision:.4f}",
            'recall': f"{perf.recall:.4f}",
            'epochs': perf.epochs,
            'batch_size': perf.batch_size,
            'train_samples': perf.train_samples,
            'test_samples': perf.test_samples,
            'model_path': perf.model_path,
            'report_path': perf.report_path
        }
        reports_data.append(report_info)
    
    return render_template('Admin/reports.html', performances=reports_data, reports_count=len(reports_data))

@app.route('/admin/reports/<int:report_id>/download')
@login_required
def download_report(report_id):
    if current_user.role != 'admin': return redirect(url_for('index'))
    
    perf = TrainingPerformance.query.get(report_id)
    if not perf or not perf.report_path:
        flash('Report not found')
        return redirect(url_for('admin_reports'))
    
    if os.path.exists(perf.report_path):
        return send_file(perf.report_path, as_attachment=True)
    else:
        flash('Report file not found')
        return redirect(url_for('admin_reports'))

@app.route('/admin/logs')
@login_required
def admin_logs():
    if current_user.role != 'admin': return redirect(url_for('index'))
    return render_template('Admin/logs.html')

# User Routes
@app.route('/user/dashboard')
@login_required
def user_dashboard():
    logs = PredictionLog.query.filter_by(user_id=current_user.id).order_by(PredictionLog.timestamp.desc()).limit(5).all()
    return render_template('User/home.html', logs=logs)

@app.route('/user/profile')
@login_required
def user_profile():
    return render_template('User/profile.html', user=current_user)

@app.route('/user/prediction/upload', methods=['GET', 'POST'])
@login_required
def user_prediction_upload():
    result = None
    graph_data = None
    confidence_data = None
    class_probs = None
    error = None
    
    if request.method == 'POST':
        file = request.files.get('datafile')
        if file and file.filename != '':
            try:
                # Save uploaded file temporarily
                filename = secure_filename(file.filename)
                temp_path = os.path.join(app.config['UPLOAD_FOLDER'], f"temp_{current_user.id}_{filename}")
                file.save(temp_path)
                
                # Load best model
                model, model_error = load_best_model()
                if model is None:
                    error = f"No trained model available: {model_error}"
                    os.remove(temp_path)
                else:
                    # Make prediction
                    pred_result, pred_error = predict_from_file(temp_path, model)
                    
                    if pred_error:
                        error = pred_error
                    else:
                        result = {
                            'predicted_class': pred_result['predicted_class'],
                            'confidence': f"{pred_result['confidence']*100:.2f}%",
                            'confidence_value': pred_result['confidence']
                        }
                        
                        # Prepare class probabilities for display
                        class_probs = pred_result['class_probabilities']
                        
                        # Prepare graph data (bar chart for class probabilities)
                        graph_data = {
                            'labels': list(class_probs.keys()),
                            'data': [round(v*100, 2) for v in class_probs.values()]
                        }
                        
                        # Save prediction log
                        try:
                            log = PredictionLog(
                                user_id=current_user.id,
                                filename=filename,
                                prediction=pred_result['predicted_class'],
                                confidence=pred_result['confidence']
                            )
                            db.session.add(log)
                            db.session.commit()
                        except Exception as e:
                            print(f"Error saving log: {str(e)}")
                        
                        flash('✓ Prediction completed successfully!')
                    
                    # Clean up temp file
                    try:
                        os.remove(temp_path)
                    except:
                        pass
            
            except Exception as e:
                error = f"Error processing file: {str(e)}"
                flash(error)
        else:
            flash('Please select a file to upload')
    
    return render_template('User/prediction_upload.html', 
                         result=result, 
                         graph_data=graph_data,
                         class_probs=class_probs,
                         error=error)

@app.route('/user/prediction/fields', methods=['GET', 'POST'])
@login_required
def user_prediction_fields():
    result = None
    graph_data = None
    class_probs = None
    error = None
    
    if request.method == 'POST':
        sample_no_str = request.form.get('sample_no', '')
        
        if not sample_no_str:
            flash('Please enter a sample number')
        else:
            try:
                sample_no = int(sample_no_str)
                
                # Load best model
                model, model_error = load_best_model()
                if model is None:
                    error = f"No trained model available: {model_error}"
                else:
                    # Make prediction on sample
                    pred_result, pred_error = predict_from_sample(sample_no, model=model)
                    
                    if pred_error:
                        error = pred_error
                    else:
                        result = {
                            'sample_no': pred_result['sample_no'],
                            'actual_class': pred_result.get('actual_class', 'Unknown'),
                            'predicted_class': pred_result['predicted_class'],
                            'confidence': f"{pred_result['confidence']*100:.2f}%",
                            'confidence_value': pred_result['confidence'],
                            'correct': pred_result.get('correct', False)
                        }
                        
                        # Prepare class probabilities
                        class_probs = pred_result['class_probabilities']
                        
                        # Prepare graph data for class probabilities
                        graph_data = {
                            'labels': list(class_probs.keys()),
                            'data': [round(v*100, 2) for v in class_probs.values()]
                        }
                        
                        # Save prediction log
                        try:
                            log = PredictionLog(
                                user_id=current_user.id,
                                filename=f"Sample_{sample_no}",
                                prediction=pred_result['predicted_class'],
                                confidence=pred_result['confidence']
                            )
                            db.session.add(log)
                            db.session.commit()
                        except Exception as e:
                            print(f"Error saving log: {str(e)}")
                        
                        flash('✓ Prediction completed successfully!')
            
            except ValueError:
                error = "Sample number must be a valid integer"
                flash(error)
            except Exception as e:
                error = f"Error during prediction: {str(e)}"
                flash(error)
    
    return render_template('User/prediction_fields.html', 
                         result=result, 
                         graph_data=graph_data,
                         class_probs=class_probs,
                         error=error)

@app.route('/user/logs')
@login_required
def user_logs():
    try:
        logs = PredictionLog.query.filter_by(user_id=current_user.id).order_by(PredictionLog.timestamp.desc()).all()
        
        # Calculate statistics
        total_predictions = len(logs)
        if total_predictions > 0:
            avg_confidence = np.mean([log.confidence for log in logs])
            
            # Class distribution
            class_distribution = {}
            confidence_values = []
            avg_confidence_by_class = {}
            
            for log in logs:
                pred_class = log.prediction
                class_distribution[pred_class] = class_distribution.get(pred_class, 0) + 1
                confidence_values.append(log.confidence)
                
                # Track average confidence per class
                if pred_class not in avg_confidence_by_class:
                    avg_confidence_by_class[pred_class] = []
                avg_confidence_by_class[pred_class].append(log.confidence)
            
            # Calculate average confidence per class
            for class_name in avg_confidence_by_class:
                avg_confidence_by_class[class_name] = f"{(np.mean(avg_confidence_by_class[class_name])*100):.2f}%"
            
            # Most common class
            most_common_class = max(class_distribution, key=class_distribution.get) if class_distribution else 'N/A'
            
            # Confidence trend (for line chart)
            confidence_trend = [log.confidence for log in logs]
        else:
            avg_confidence = 0
            class_distribution = {}
            most_common_class = 'N/A'
            confidence_values = []
            avg_confidence_by_class = {}
            confidence_trend = []
        
        stats = {
            'total_predictions': total_predictions,
            'avg_confidence': avg_confidence,
            'most_common_class': most_common_class,
            'class_distribution': class_distribution,
            'avg_confidence_by_class': avg_confidence_by_class,
            'confidence_trend': confidence_trend
        }
        
    except Exception as e:
        print(f"Error loading logs: {str(e)}")
        logs = []
        stats = {
            'total_predictions': 0,
            'avg_confidence': 0,
            'most_common_class': 'N/A',
            'class_distribution': {},
            'avg_confidence_by_class': {},
            'confidence_trend': []
        }
    
    return render_template('User/logs.html', logs=logs, stats=stats)

if __name__ == '__main__':
    app.run(debug=True)
