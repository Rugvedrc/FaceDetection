import json
from datetime import datetime
from flask_sqlalchemy import SQLAlchemy
import numpy as np

db = SQLAlchemy()


class Student(db.Model):
    __tablename__ = 'students'

    id          = db.Column(db.Integer, primary_key=True)
    student_id  = db.Column(db.String(50), unique=True, nullable=False, index=True)
    name        = db.Column(db.String(100), nullable=False)
    email       = db.Column(db.String(150), default='')
    department  = db.Column(db.String(100), default='')
    photo_path  = db.Column(db.String(255), default='')
    face_encoding = db.Column(db.Text)          # JSON array
    sample_count  = db.Column(db.Integer, default=0)
    is_active   = db.Column(db.Boolean, default=True)
    created_at  = db.Column(db.DateTime, default=datetime.utcnow)

    records = db.relationship('AttendanceRecord', backref='student', lazy='dynamic')

    def set_encoding(self, encoding: np.ndarray):
        self.face_encoding = json.dumps(encoding.tolist())

    def get_encoding(self) -> 'np.ndarray | None':
        if self.face_encoding:
            return np.array(json.loads(self.face_encoding), dtype=np.float32)
        return None

    def to_dict(self):
        return {
            'id': self.id,
            'student_id': self.student_id,
            'name': self.name,
            'email': self.email,
            'department': self.department,
            'photo_path': self.photo_path,
            'sample_count': self.sample_count,
            'is_active': self.is_active,
            'created_at': self.created_at.strftime('%Y-%m-%d %H:%M'),
        }


class AttendanceRecord(db.Model):
    __tablename__ = 'attendance_records'

    id          = db.Column(db.Integer, primary_key=True)
    student_id  = db.Column(db.String(50), db.ForeignKey('students.student_id'), nullable=False, index=True)
    date        = db.Column(db.Date, nullable=False, index=True)
    time_in     = db.Column(db.Time, nullable=False)
    status      = db.Column(db.String(20), default='Present')   # Present | Late
    confidence  = db.Column(db.Float, default=0.0)
    marked_at   = db.Column(db.DateTime, default=datetime.utcnow)

    def to_dict(self):
        student_name = self.student.name if self.student else 'Unknown'
        dept = self.student.department if self.student else ''
        return {
            'id': self.id,
            'student_id': self.student_id,
            'name': student_name,
            'department': dept,
            'date': self.date.isoformat(),
            'time_in': self.time_in.strftime('%H:%M:%S'),
            'status': self.status,
            'confidence': round(self.confidence * 100, 1),
        }
