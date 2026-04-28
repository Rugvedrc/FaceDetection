import base64, io, logging, os, time
from datetime import datetime, date, timedelta
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from flask import Flask, jsonify, render_template, request, send_file
from flask_sqlalchemy import SQLAlchemy

from config import Config
from models import db, Student, AttendanceRecord
from face_service import FaceService

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s %(levelname)s %(name)s: %(message)s')
logger = logging.getLogger(__name__)

# ── App setup ────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config.from_object(Config)

db.init_app(app)

face_svc: FaceService = None   # initialised after first request

# Cooldown: student_id → epoch time of last mark
_cooldown: dict = {}

# Multi-frame vote tracker: student_id → consecutive hit count
# A student is only marked after VOTE_THRESHOLD consecutive recognitions.
_vote_tracker: dict = {}
VOTE_THRESHOLD = 3   # frames needed before marking


# ── Helpers ──────────────────────────────────────────────────────────────────
def get_face_svc() -> FaceService:
    global face_svc
    if face_svc is None:
        face_svc = FaceService(
            models_dir=app.config['MODELS_DIR'],
            score_threshold=app.config['DETECTION_SCORE_THRESHOLD'],
            nms_threshold=app.config['DETECTION_NMS_THRESHOLD'],
            recognition_threshold=app.config['RECOGNITION_THRESHOLD'],
        )
        _load_cache()
    return face_svc


def _load_cache():
    """Load all active student encodings into memory."""
    with app.app_context():
        students = Student.query.filter_by(is_active=True).all()
        for s in students:
            enc = s.get_encoding()
            if enc is not None:
                face_svc.cache_add(s.student_id, enc)
        logger.info("Cache loaded: %d students", face_svc.cache_size())


def decode_b64_image(data_url: str, max_dim: int = 640) -> np.ndarray:
    """Decode base64 image and downscale to max_dim for speed."""
    if ',' in data_url:
        data_url = data_url.split(',', 1)[1]
    raw = base64.b64decode(data_url)
    img = Image.open(io.BytesIO(raw)).convert('RGB')
    # Downscale large frames — SFace works fine at 640px
    w, h = img.size
    if max(w, h) > max_dim:
        scale = max_dim / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.BILINEAR)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _in_cooldown(student_id: str) -> bool:
    last = _cooldown.get(student_id, 0)
    return (time.time() - last) < app.config['ATTENDANCE_COOLDOWN']


def _mark_attendance(student_id: str, confidence: float):
    now = datetime.now()
    today = now.date()
    cutoff = app.config['LATE_CUTOFF_HOUR']
    status = 'Late' if now.hour >= cutoff else 'Present'
    existing = AttendanceRecord.query.filter_by(student_id=student_id, date=today).first()
    if existing:
        return existing
    rec = AttendanceRecord(
        student_id=student_id,
        date=today,
        time_in=now.time(),
        status=status,
        confidence=confidence,
    )
    db.session.add(rec)
    db.session.commit()
    _cooldown[student_id] = time.time()
    return rec


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    today = date.today()
    total_students = Student.query.filter_by(is_active=True).count()
    today_count = AttendanceRecord.query.filter_by(date=today).count()
    absent_count = max(0, total_students - today_count)

    weekly = []
    for i in range(7):
        d = today - timedelta(days=6 - i)
        c = AttendanceRecord.query.filter_by(date=d).count()
        weekly.append({'day': d.strftime('%a %d'), 'count': c})

    recent = (AttendanceRecord.query
              .filter_by(date=today)
              .order_by(AttendanceRecord.marked_at.desc())
              .limit(8).all())

    return render_template('index.html',
                           total_students=total_students,
                           today_count=today_count,
                           absent_count=absent_count,
                           weekly=weekly,
                           recent=recent,
                           today_str=today.strftime('%B %d, %Y'))


# ── Students ─────────────────────────────────────────────────────────────────

@app.route('/students')
def students():
    all_students = Student.query.order_by(Student.created_at.desc()).all()
    return render_template('students.html', students=all_students)


@app.route('/api/students', methods=['GET'])
def api_students():
    q = Student.query.filter_by(is_active=True).all()
    return jsonify([s.to_dict() for s in q])


@app.route('/api/students/<student_id>/toggle', methods=['POST'])
def toggle_student(student_id):
    s = Student.query.filter_by(student_id=student_id).first_or_404()
    s.is_active = not s.is_active
    db.session.commit()
    if not s.is_active:
        get_face_svc().cache_remove(student_id)
    else:
        enc = s.get_encoding()
        if enc is not None:
            get_face_svc().cache_add(student_id, enc)
    return jsonify({'success': True, 'is_active': s.is_active})


@app.route('/api/students/<student_id>', methods=['DELETE'])
def delete_student(student_id):
    s = Student.query.filter_by(student_id=student_id).first_or_404()
    AttendanceRecord.query.filter_by(student_id=student_id).delete()
    get_face_svc().cache_remove(student_id)
    db.session.delete(s)
    db.session.commit()
    return jsonify({'success': True})


# ── Registration ──────────────────────────────────────────────────────────────

@app.route('/register')
def register_page():
    return render_template('register.html')


@app.route('/api/register', methods=['POST'])
def api_register():
    data = request.get_json(silent=True) or {}
    student_id = data.get('student_id', '').strip()
    name       = data.get('name', '').strip()
    email      = data.get('email', '').strip()
    department = data.get('department', '').strip()
    frames_b64 = data.get('frames', [])

    if not student_id or not name:
        return jsonify({'success': False, 'error': 'Student ID and Name are required'})
    if Student.query.filter_by(student_id=student_id).first():
        return jsonify({'success': False, 'error': f'ID "{student_id}" already registered'})
    if len(frames_b64) < 3:
        return jsonify({'success': False, 'error': 'Need at least 3 face captures'})

    svc = get_face_svc()
    encodings = []
    face_dir = Path(app.config['FACES_DIR']) / f"{student_id}_{name}"
    face_dir.mkdir(parents=True, exist_ok=True)
    photo_path = ''

    for i, b64 in enumerate(frames_b64[:10]):
        try:
            frame = decode_b64_image(b64)
            result = svc.best_face_encoding(frame)
            if result is None:
                continue
            enc, conf = result
            encodings.append(enc)
            img_path = str(face_dir / f"{i+1}.jpg")
            cv2.imwrite(img_path, frame)
            if i == 0:
                photo_path = f"data/faces/{student_id}_{name}/1.jpg"
        except Exception as e:
            logger.warning("Frame %d error: %s", i, e)

    if len(encodings) < 3:
        return jsonify({'success': False,
                        'error': 'Could not detect face in enough frames. Try better lighting.'})

    avg_enc = FaceService.average_encoding(encodings)

    student = Student(
        student_id=student_id, name=name,
        email=email, department=department,
        photo_path=photo_path,
        sample_count=len(encodings),
    )
    student.set_encoding(avg_enc)
    db.session.add(student)
    db.session.commit()

    svc.cache_add(student_id, avg_enc)
    logger.info("Registered student %s (%s) with %d samples", student_id, name, len(encodings))
    return jsonify({'success': True, 'message': f'{name} registered successfully!'})


# ── Live Attendance ───────────────────────────────────────────────────────────

@app.route('/live')
def live_page():
    return render_template('live.html')


@app.route('/api/recognize', methods=['POST'])
def api_recognize():
    data = request.get_json(silent=True) or {}
    b64 = data.get('frame', '')
    if not b64:
        return jsonify({'success': False, 'error': 'No frame'})

    svc = get_face_svc()
    try:
        frame = decode_b64_image(b64)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

    faces = svc.detect(frame)
    if len(faces) == 0:
        # Decay all vote counts when no face present
        for sid in list(_vote_tracker.keys()):
            _vote_tracker[sid] = max(0, _vote_tracker[sid] - 1)
        return jsonify({'success': False, 'status': 'no_face'})

    results = []
    seen_sids = set()

    for face in faces:
        try:
            enc = svc.encode(frame, face)
            match = svc.match(enc)
            if match:
                sid, score = match
                seen_sids.add(sid)
                student = Student.query.filter_by(student_id=sid, is_active=True).first()
                if not student:
                    continue
                conf_pct = round(score * 100, 1)

                if _in_cooldown(sid):
                    _vote_tracker[sid] = 0
                    results.append({'student_id': sid, 'name': student.name,
                                    'department': student.department,
                                    'confidence': conf_pct,
                                    'status': 'Already Marked', 'marked': False,
                                    'votes': 0, 'vote_max': VOTE_THRESHOLD})
                    continue

                # Multi-frame vote: increment then check threshold
                _vote_tracker[sid] = _vote_tracker.get(sid, 0) + 1
                votes = _vote_tracker[sid]

                if votes >= VOTE_THRESHOLD:
                    rec = _mark_attendance(sid, score)
                    _vote_tracker[sid] = 0
                    results.append({'student_id': sid, 'name': student.name,
                                    'department': student.department,
                                    'confidence': conf_pct, 'status': rec.status,
                                    'time': rec.time_in.strftime('%H:%M:%S'),
                                    'marked': True,
                                    'votes': VOTE_THRESHOLD, 'vote_max': VOTE_THRESHOLD})
                else:
                    results.append({'student_id': sid, 'name': student.name,
                                    'department': student.department,
                                    'confidence': conf_pct,
                                    'status': f'Verifying… ({votes}/{VOTE_THRESHOLD})',
                                    'marked': False,
                                    'votes': votes, 'vote_max': VOTE_THRESHOLD})
            else:
                results.append({'name': 'Unknown', 'confidence': 0,
                                'marked': False, 'votes': 0, 'vote_max': VOTE_THRESHOLD})
        except Exception as e:
            logger.warning("Recognition error: %s", e)

    # Decay votes for faces no longer visible
    for sid in list(_vote_tracker.keys()):
        if sid not in seen_sids:
            _vote_tracker[sid] = max(0, _vote_tracker[sid] - 1)

    return jsonify({'success': True, 'results': results})



# ── Attendance Records ────────────────────────────────────────────────────────

@app.route('/attendance')
def attendance_page():
    return render_template('attendance.html')


@app.route('/api/attendance')
def api_attendance():
    date_from = request.args.get('from', (date.today() - timedelta(days=7)).isoformat())
    date_to   = request.args.get('to',   date.today().isoformat())
    dept      = request.args.get('dept', '')

    q = (AttendanceRecord.query
         .filter(AttendanceRecord.date >= date_from,
                 AttendanceRecord.date <= date_to)
         .order_by(AttendanceRecord.date.desc(), AttendanceRecord.time_in.desc()))

    records = [r.to_dict() for r in q.all()]
    if dept:
        records = [r for r in records if r.get('department') == dept]
    return jsonify(records)


@app.route('/api/attendance/export')
def export_attendance():
    import pandas as pd
    date_from = request.args.get('from', (date.today() - timedelta(days=7)).isoformat())
    date_to   = request.args.get('to',   date.today().isoformat())

    records = api_attendance().get_json()
    df = pd.DataFrame(records)
    export_dir = Path(app.config['EXPORTS_DIR'])
    export_dir.mkdir(parents=True, exist_ok=True)
    path = export_dir / f"attendance_{date_from}_{date_to}.csv"
    df.to_csv(path, index=False)
    return send_file(str(path), as_attachment=True,
                     download_name=path.name, mimetype='text/csv')


@app.route('/api/stats')
def api_stats():
    today = date.today()
    total = Student.query.filter_by(is_active=True).count()
    today_c = AttendanceRecord.query.filter_by(date=today).count()
    return jsonify({
        'total_students': total,
        'today_present': today_c,
        'today_absent': max(0, total - today_c),
        'cache_size': get_face_svc().cache_size(),
    })


# ── Bootstrap ────────────────────────────────────────────────────────────────
def create_app():
    with app.app_context():
        db.create_all()
        Path(app.config['FACES_DIR']).mkdir(parents=True, exist_ok=True)
        Path(app.config['EXPORTS_DIR']).mkdir(parents=True, exist_ok=True)
    return app


if __name__ == '__main__':
    create_app()
    # Warm up face service (downloads models if needed)
    with app.app_context():
        get_face_svc()
    app.run(debug=True, threaded=True)