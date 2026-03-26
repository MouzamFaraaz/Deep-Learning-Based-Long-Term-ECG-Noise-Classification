from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from datetime import datetime

db = SQLAlchemy()

class User(db.Model, UserMixin):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    email = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(100), nullable=False)
    phone = db.Column(db.String(15))
    gender = db.Column(db.String(10))
    address = db.Column(db.Text)
    role = db.Column(db.String(10), default='user') # 'admin' or 'user'

class TrainingPerformance(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    model_name = db.Column(db.String(100))
    accuracy = db.Column(db.Float, default=0.0)
    loss = db.Column(db.Float, default=0.0)
    f1_score = db.Column(db.Float, default=0.0)
    precision = db.Column(db.Float, default=0.0)
    recall = db.Column(db.Float, default=0.0)
    model_path = db.Column(db.String(300), default='')
    report_path = db.Column(db.String(300), default='')
    epochs = db.Column(db.Integer, default=0)
    batch_size = db.Column(db.Integer, default=0)
    train_samples = db.Column(db.Integer, default=0)
    test_samples = db.Column(db.Integer, default=0)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)

class PredictionLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))
    filename = db.Column(db.String(200))
    prediction = db.Column(db.String(50))
    confidence = db.Column(db.Float)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
