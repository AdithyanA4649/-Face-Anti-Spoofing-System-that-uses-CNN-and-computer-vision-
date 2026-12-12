from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
import os
import tempfile
import cv2
import numpy as np

# Ensure Keras has a writable cache/config directory even in restricted environments
_default_keras_dir = os.path.join(os.path.expanduser('~'), '.keras')
if 'KERAS_HOME' not in os.environ:
    try:
        os.makedirs(_default_keras_dir, exist_ok=True)
        _keras_cfg = os.path.join(_default_keras_dir, 'keras.json')
        if os.path.exists(_keras_cfg):
            with open(_keras_cfg, 'r', encoding='utf-8'):
                pass
    except OSError:
        os.environ['KERAS_HOME'] = os.path.join(tempfile.gettempdir(), 'keras_home')

import keras
from keras.models import load_model

app = Flask(__name__)

# Define the folder to store uploaded videos
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'Uploads')
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

ALLOWED_EXTENSIONS = {'.mp4', '.mov', '.avi', '.mkv', '.webm'}


def is_allowed_video(filename):
    """Return True if the filename has a supported video extension."""
    _, ext = os.path.splitext(filename)
    return ext.lower() in ALLOWED_EXTENSIONS


@keras.saving.register_keras_serializable(package="AntiSpoof")
class L1Distance(keras.layers.Layer):
    """Compute element-wise L1 distance |a - b| between two embeddings."""

    def call(self, inputs):
        return keras.ops.abs(inputs[0] - inputs[1])

    def compute_output_shape(self, input_shape):
        return input_shape[0]


# Load the trained Siamese model in .keras format
model_path = os.path.join(BASE_DIR, 'siamese_model.keras')
print("Loading model from:", model_path)
siamese_model = None
model_load_error = None
target_height, target_width = 128, 128

try:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained model file not found: {model_path}")
    siamese_model = load_model(
        model_path,
        custom_objects={'L1Distance': L1Distance},
    )
    input_shape = siamese_model.inputs[0].shape
    if len(input_shape) >= 3 and input_shape[1] and input_shape[2]:
        target_height, target_width = int(input_shape[1]), int(input_shape[2])
    print("Model loaded successfully.")
    print("Model inputs:", [inp.shape for inp in siamese_model.inputs])
    print("Model outputs:", [out.shape for out in siamese_model.outputs])
except Exception as e:
    siamese_model = None
    model_load_error = f"{type(e).__name__}: {e}"
    print("Model loading failed:", model_load_error)


def extract_two_frames(video_path):
    """Extract two valid frames from an uploaded video file."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, None, 'Error loading video'

    valid_frames = []
    try:
        while len(valid_frames) < 2:
            ret, frame = cap.read()
            if not ret:
                break
            if frame is not None and frame.size > 0:
                valid_frames.append(frame)
    finally:
        cap.release()

    if len(valid_frames) < 2:
        return None, None, 'Error reading two valid frames from video'

    return valid_frames[0], valid_frames[1], None


# Function to preprocess a video frame (matches Model/train_siamese.py)
def preprocess_frame(frame):
    frame = cv2.resize(frame, (target_width, target_height))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = frame.astype(np.float32) / 255.0  # Normalize pixel values to float32 in [0, 1]
    frame = np.expand_dims(frame, axis=0)  # Add batch dimension -> (1, H, W, 3)
    return frame


def predict_class(frame1, frame2):
    if siamese_model is None:
        raise RuntimeError(model_load_error or "Siamese model is not loaded")

    if len(siamese_model.inputs) != 2:
        raise ValueError(f"Expected 2 model inputs, found {len(siamese_model.inputs)}")

    pred = siamese_model.predict([frame1, frame2], verbose=0)
    pred = np.asarray(pred)
    if pred.ndim != 2 or pred.shape[1] != 2:
        raise ValueError(f"Unexpected model output shape: {pred.shape}")

    probs = pred[0]
    if not np.all(np.isfinite(probs)):
        raise ValueError("Model output contains non-finite values")

    pred_class = int(np.argmax(probs))
    # Notebook training label mapping: 0 -> Spoof (cut-out printouts), 1 -> Genuine (live_selfie/live_video)
    predicted_label = "Spoof" if pred_class == 0 else "Genuine"

    confidence = None
    prob_sum = float(np.sum(probs))
    if np.all(probs >= 0.0) and np.all(probs <= 1.0) and abs(prob_sum - 1.0) < 1e-3:
        confidence = f"{float(probs[pred_class]) * 100:.2f}%"

    return predicted_label, confidence


# Route to upload a video file
@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return render_template('index.html', error='No file part', model_error=model_load_error)

    file = request.files['file']
    if file.filename == '':
        return render_template('index.html', error='No selected file', model_error=model_load_error)

    filename = secure_filename(file.filename)
    if not filename:
        return render_template('index.html', error='Invalid file name', model_error=model_load_error)

    if not is_allowed_video(filename):
        return render_template(
            'index.html',
            error='Unsupported file type. Please upload a video (.mp4, .mov, .avi, .mkv, .webm).',
            model_error=model_load_error,
        )

    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    try:
        file.save(file_path)
        return redirect(url_for('process_video', filename=filename))
    except Exception as e:
        return render_template('index.html', error=f'File upload failed: {e}', model_error=model_load_error)


# Route to process and classify the uploaded video
@app.route('/process', methods=['GET'])
def process_video():
    print("Video processing started")
    raw_name = request.args.get('filename')
    filename = secure_filename(raw_name) if raw_name else ''
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename) if filename else None
    if not filename or not file_path or not os.path.isfile(file_path):
        print("File path error:", raw_name)
        return render_template('index.html', error='Invalid or missing uploaded video file', model_error=model_load_error)

    if siamese_model is None:
        return render_template(
            'process.html',
            error=f"Model loading failed: {model_load_error}",
        )

    frame1, frame2, frame_error = extract_two_frames(file_path)
    if frame_error:
        return render_template('process.html', error=frame_error)

    try:
        frame1 = preprocess_frame(frame1)
        frame2 = preprocess_frame(frame2)
        predicted_label, confidence = predict_class(frame1, frame2)
    except Exception as e:
        return render_template(
            'process.html',
            error=f"Prediction failed: {type(e).__name__}: {e}",
        )

    return render_template(
        'process.html',
        message='Video processed successfully',
        predicted_label=predicted_label,
        confidence=confidence,
    )


@app.route('/')
def index():
    return render_template('index.html', model_error=model_load_error)


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=True, use_reloader=False)
