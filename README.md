# Anti-Spoofing Project Using Deep Learning

## Project Introduction
This project implements a face anti-spoofing detection system with a Flask web interface (`WebApp/app.py`), a lightweight Siamese training pipeline (`Model/train_siamese.py`), and the original exploratory notebook (`Model/anti-spoofing-project-using-dl.ipynb`). Users upload a video via the web interface, and the backend extracts two frames, preprocesses them to `128x128` RGB tensors, and passes them to the trained Siamese Neural Network (`WebApp/siamese_model.keras`) to classify the input as **Genuine** or **Spoof**.

## Technologies Used
- **Python 3.11**
- **Flask** (web server, file upload, Jinja2 HTML templates)
- **TensorFlow / Keras** (deep learning model loading and inference)
- **OpenCV (`opencv-python`)** (video decoding and frame resizing)
- **NumPy** (array manipulation and normalization)
- **Scikit-learn** (dataset splitting and evaluation in the notebook)

## Project Folder Structure
```text
Deep LEarning project/
├── Dataset/
│   ├── anti-spoofing.csv
│   ├── README.md
│   ├── cut-out printouts/   # 9 .mp4 spoof videos
│   ├── live_selfie/         # 9 .jpg genuine images
│   ├── live_video/          # 9 .mp4 genuine videos
│   ├── printouts/           # 9 .mp4 spoof videos
│   └── replay/              # 9 .mp4 spoof videos
├── Images/                  # Training/evaluation screenshots
├── Model/
│   ├── anti-spoofing-project-using-dl.ipynb
│   ├── train_siamese.py     # Lightweight training & evaluation script
│   └── README.md
├── WebApp/
│   ├── app.py               # Main Flask application
│   ├── siamese_model.keras  # Trained lightweight Siamese CNN (~1.37 MB)
│   ├── model.h5             # Original incomplete .h5 model (26 KB, kept as original file)
│   ├── README.md
│   ├── static/styles.css
│   ├── templates/
│   │   ├── index.html
│   │   ├── process.html
│   │   └── upload.html
│   └── Uploads/             # Uploaded video storage
├── Backups/                 # Backups of original WebApp files
├── .venv/                   # Local Python virtual environment
├── requirements.txt
└── README.md
```

## Installation & Dependency Setup (Windows PowerShell)

1. Open PowerShell in the project root (`d:\Deep LEarning project`).
2. Create and activate the virtual environment (if `.venv` does not already exist):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. Install dependencies from `requirements.txt`:
   ```powershell
   python -m pip install -r requirements.txt
   ```

## How to Run the Application

1. Activate the virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
2. Start the Flask application:
   ```powershell
   python WebApp\app.py
   ```
3. Open your browser and navigate to:
   - `http://127.0.0.1:5000`

## How to Upload and Test a Video

1. Open `http://127.0.0.1:5000` in your browser.
2. Click **Choose file** and select a supported video file (`.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`), such as a sample from `Dataset/live_video/` or `Dataset/cut-out printouts/`.
3. Click **Upload and Detect**.
4. The server validates the file extension, saves it under `WebApp/Uploads/`, extracts the first two valid frames, converts BGR to RGB, resizes each to `128x128x3` normalized to `[0, 1]`, and runs inference through `WebApp/siamese_model.keras`.
5. Note: If the model fails to load, the page displays the exact model loading error rather than returning a fake prediction.

## Model Architecture Explanation
The original notebook explored three architectures (a 5-class baseline CNN, a toy sequence LSTM/RNN, and a Siamese Neural Network). The Flask application (`WebApp/app.py`) uses a lightweight **Siamese Neural Network** trained by `Model/train_siamese.py` and saved to `WebApp/siamese_model.keras` (`106,402` parameters, ~1.37 MB):

- **Inputs**: Two RGB image tensors of shape `(None, 128, 128, 3)` (`left_frame`, `right_frame`).
- **Shared Feature Extractor (`cnn_backbone`)**:
  - `Conv2D(16, 3x3, relu)` -> `BatchNormalization` -> `MaxPooling2D(2x2)`
  - `Conv2D(32, 3x3, relu)` -> `BatchNormalization` -> `MaxPooling2D(2x2)`
  - `Conv2D(64, 3x3, relu)` -> `BatchNormalization` -> `MaxPooling2D(2x2)`
  - `Conv2D(128, 3x3, relu)` -> `GlobalAveragePooling2D()` -> `Dropout(0.3)` -> `Dense(64, relu)`
- **Comparison Head**: Combines element-wise L1 distance `|encoded_left - encoded_right|` (`L1Distance` layer) and average embedding `(encoded_left + encoded_right) / 2`, followed by `Dropout(0.3)` and `Dense(2, softmax)` (`0` = `Spoof`, `1` = `Genuine`).

### Training & Validation Summary (Subject-Split Evaluation)
- Split strictly by subject ID (`28` train videos: `7 Genuine / 21 Spoof`; `8` unseen validation videos: `2 Genuine / 6 Spoof`) with balanced pair sampling (`336` train pairs, `96` validation pairs).
- Best epoch (`Epoch 10`, restored via `EarlyStopping`):
  - Train Loss: `0.5780`, Train Accuracy: `72.92%`
  - Validation Loss: `0.4546`, Validation Accuracy: `79.17%` (`76/96` pairs)
  - Held-out video-level check (first 2 frames per video): `7/8` videos classified correctly (1 false genuine on a held-out `replay` video).

## Known Limitations
1. **Small dataset size**: The local `Dataset/` contains only 36 videos (9 per video category), so generalization to unseen lighting, cameras, or spoofing attacks outside this dataset is limited.
2. **Original `WebApp/model.h5` is incomplete**: The original `26,824`-byte `WebApp/model.h5` lacked weights for 4 of 5 CNN layers due to a Keras 3.2.1 HDF5 serialization bug; `WebApp/app.py` now loads `WebApp/siamese_model.keras` instead.
3. **Notebook inconsistencies**: `Model/anti-spoofing-project-using-dl.ipynb` had unnormalized Cell 2 training inputs, mismatched file extensions, and swapped Cell 3 test labels; `Model/train_siamese.py` provides the corrected training pipeline.
