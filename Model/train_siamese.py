import os
import tempfile

# Ensure Keras has a writable cache/config directory
_default_keras_dir = os.path.join(os.path.expanduser("~"), ".keras")
if "KERAS_HOME" not in os.environ:
    try:
        os.makedirs(_default_keras_dir, exist_ok=True)
        _keras_cfg = os.path.join(_default_keras_dir, "keras.json")
        if os.path.exists(_keras_cfg):
            with open(_keras_cfg, "r", encoding="utf-8"):
                pass
    except OSError:
        os.environ["KERAS_HOME"] = os.path.join(tempfile.gettempdir(), "keras_home")

import cv2
import numpy as np
import keras
from keras import layers, Model
from sklearn.metrics import classification_report, confusion_matrix

SEED = 42
np.random.seed(SEED)
keras.utils.set_random_seed(SEED)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "Dataset")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "WebApp", "siamese_model.keras")

IMG_HEIGHT = 128
IMG_WIDTH = 128
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

# Class mapping consistent with original training notebook Cell 2:
# 0 -> Spoof, 1 -> Genuine
SPOOF_FOLDERS = ["cut-out printouts", "printouts", "replay"]
GENUINE_FOLDERS = ["live_video"]


@keras.saving.register_keras_serializable(package="AntiSpoof")
class L1Distance(layers.Layer):
    """Compute element-wise L1 distance |a - b| between two embeddings."""

    def call(self, inputs):
        return keras.ops.abs(inputs[0] - inputs[1])

    def compute_output_shape(self, input_shape):
        return input_shape[0]


def preprocess_frame(frame):
    """Resize BGR OpenCV frame, convert to RGB, and normalize to [0, 1]."""
    frame = cv2.resize(frame, (IMG_WIDTH, IMG_HEIGHT))
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frame.astype(np.float32) / 255.0


def sample_video_pairs(video_path, num_pairs):
    """Sample balanced short-gap and medium-gap frame pairs from a video quickly."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    try:
        # Target ~20 evenly spaced indices + first 2 frames so we avoid decoding all 4K frames
        if total_frames > 10:
            target_indices = {0, 1}
            n_samples = min(max(num_pairs + 4, 16), total_frames)
            for pos in np.linspace(0, total_frames - 1, num=n_samples, dtype=int):
                target_indices.add(int(pos))
                if pos + 1 < total_frames:
                    target_indices.add(int(pos + 1))

            max_idx = max(target_indices)
            idx = 0
            while idx <= max_idx:
                if idx in target_indices:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    if frame is not None and frame.size > 0:
                        frames.append(preprocess_frame(frame))
                else:
                    # grab() skips costly color conversion/copy on non-target frames
                    if not cap.grab():
                        break
                idx += 1
        else:
            while len(frames) < num_pairs * 2:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame is not None and frame.size > 0:
                    frames.append(preprocess_frame(frame))
    finally:
        cap.release()

    if len(frames) < 2:
        return []

    pairs = []
    # Include the first-pair pattern used by the WebApp (frame 0 with frame 1)
    pairs.append((frames[0], frames[1]))
    if len(frames) > 3:
        pairs.append((frames[0], frames[3]))

    rng = np.random.default_rng(SEED + abs(hash(os.path.basename(video_path))) % 10000)
    while len(pairs) < num_pairs:
        i = int(rng.integers(0, len(frames) - 1))
        gap = int(rng.choice([1, 2, 3]))
        j = min(i + gap, len(frames) - 1)
        if j == i:
            j = i + 1 if i + 1 < len(frames) else i - 1
        pairs.append((frames[i], frames[j]))

    return pairs[:num_pairs]


def extract_subject_id(filename):
    """Extract subject prefix before '--' or '__' so the same subject stays in one split."""
    stem = os.path.splitext(filename)[0]
    return stem.split("__")[0]


def collect_videos():
    """Collect all valid video paths with class labels and subject IDs."""
    records = []
    for folder in SPOOF_FOLDERS:
        folder_path = os.path.join(DATASET_DIR, folder)
        if not os.path.isdir(folder_path):
            continue
        for fn in sorted(os.listdir(folder_path)):
            if os.path.splitext(fn)[1].lower() in VIDEO_EXTENSIONS:
                records.append({
                    "path": os.path.join(folder_path, fn),
                    "filename": fn,
                    "category": folder,
                    "label": 0,
                    "subject": extract_subject_id(fn),
                })

    for folder in GENUINE_FOLDERS:
        folder_path = os.path.join(DATASET_DIR, folder)
        if not os.path.isdir(folder_path):
            continue
        for fn in sorted(os.listdir(folder_path)):
            if os.path.splitext(fn)[1].lower() in VIDEO_EXTENSIONS:
                records.append({
                    "path": os.path.join(folder_path, fn),
                    "filename": fn,
                    "category": folder,
                    "label": 1,
                    "subject": extract_subject_id(fn),
                })
    return records


def split_by_subject(records):
    """Split videos into train and validation sets without subject overlap."""
    live_subjects = sorted({r["subject"] for r in records if r["category"] == "live_video"})
    replay_subjects = sorted({r["subject"] for r in records if r["category"] == "replay"})

    # Hold out 2 subjects from live/printout/cut-out and 2 from replay (~22% validation)
    val_subjects = set(live_subjects[-2:] + replay_subjects[-2:])
    train_records = [r for r in records if r["subject"] not in val_subjects]
    val_records = [r for r in records if r["subject"] in val_subjects]
    return train_records, val_records


def build_dataset_arrays(records, genuine_pairs=24, spoof_pairs=8):
    """Load sampled frame pairs into numpy arrays for left, right, and one-hot labels."""
    left_list, right_list, label_list = [], [], []
    for rec in records:
        n_pairs = genuine_pairs if rec["label"] == 1 else spoof_pairs
        pairs = sample_video_pairs(rec["path"], n_pairs)
        for f1, f2 in pairs:
            left_list.append(f1)
            right_list.append(f2)
            label_list.append(rec["label"])

    left_arr = np.asarray(left_list, dtype=np.float32)
    right_arr = np.asarray(right_list, dtype=np.float32)
    labels_int = np.asarray(label_list, dtype=np.int32)
    labels_oh = keras.utils.to_categorical(labels_int, num_classes=2)
    return left_arr, right_arr, labels_oh, labels_int


def build_backbone(input_shape):
    """Lightweight CNN feature extractor suitable for CPU / 8 GB RAM."""
    inp = layers.Input(shape=input_shape)
    x = layers.Conv2D(16, (3, 3), padding="same", activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(32, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D((2, 2))(x)

    x = layers.Conv2D(128, (3, 3), padding="same", activation="relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    return Model(inp, x, name="cnn_backbone")


def build_siamese_model(input_shape=(IMG_HEIGHT, IMG_WIDTH, 3)):
    """Build two-input Siamese CNN with L1 difference + average embedding comparison."""
    left_input = layers.Input(shape=input_shape, name="left_frame")
    right_input = layers.Input(shape=input_shape, name="right_frame")

    backbone = build_backbone(input_shape)
    encoded_left = backbone(left_input)
    encoded_right = backbone(right_input)

    l1_dist = L1Distance(name="l1_distance")([encoded_left, encoded_right])
    avg_emb = layers.Average(name="avg_embedding")([encoded_left, encoded_right])
    merged = layers.Concatenate(name="pair_features")([avg_emb, l1_dist])
    x = layers.Dropout(0.3)(merged)
    output = layers.Dense(2, activation="softmax", name="prediction")(x)

    model = Model(inputs=[left_input, right_input], outputs=output, name="siamese_antispoof")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main():
    records = collect_videos()
    print(f"Total videos found: {len(records)}")
    train_records, val_records = split_by_subject(records)
    print(
        f"Train videos: {len(train_records)} "
        f"(Genuine={sum(r['label'] == 1 for r in train_records)}, "
        f"Spoof={sum(r['label'] == 0 for r in train_records)})"
    )
    print(
        f"Val videos: {len(val_records)} "
        f"(Genuine={sum(r['label'] == 1 for r in val_records)}, "
        f"Spoof={sum(r['label'] == 0 for r in val_records)})"
    )

    print("Sampling and preprocessing frame pairs...")
    X_tr_l, X_tr_r, y_tr, y_tr_int = build_dataset_arrays(train_records, genuine_pairs=24, spoof_pairs=8)
    X_va_l, X_va_r, y_va, y_va_int = build_dataset_arrays(val_records, genuine_pairs=24, spoof_pairs=8)

    # Shuffle training pairs
    perm = np.random.permutation(len(y_tr_int))
    X_tr_l, X_tr_r, y_tr, y_tr_int = X_tr_l[perm], X_tr_r[perm], y_tr[perm], y_tr_int[perm]

    print(f"Train pairs: {X_tr_l.shape}, Genuine={int((y_tr_int == 1).sum())}, Spoof={int((y_tr_int == 0).sum())}")
    print(f"Val pairs:   {X_va_l.shape}, Genuine={int((y_va_int == 1).sum())}, Spoof={int((y_va_int == 0).sum())}")

    model = build_siamese_model()
    print(f"Model parameters: {model.count_params():,}")

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True,
    )

    history = model.fit(
        [X_tr_l, X_tr_r],
        y_tr,
        validation_data=([X_va_l, X_va_r], y_va),
        batch_size=16,
        epochs=15,
        callbacks=[early_stop],
        verbose=2,
    )

    tr_loss, tr_acc = model.evaluate([X_tr_l, X_tr_r], y_tr, verbose=0)
    va_loss, va_acc = model.evaluate([X_va_l, X_va_r], y_va, verbose=0)
    print(f"\nFinal Train Loss: {tr_loss:.4f} | Train Accuracy: {tr_acc * 100:.2f}%")
    print(f"Final Val Loss:   {va_loss:.4f} | Val Accuracy:   {va_acc * 100:.2f}%")

    va_probs = model.predict([X_va_l, X_va_r], verbose=0)
    va_preds = np.argmax(va_probs, axis=1)
    print("\nValidation Confusion Matrix (0=Spoof, 1=Genuine):")
    print(confusion_matrix(y_va_int, va_preds))
    print("\nValidation Classification Report:")
    print(classification_report(y_va_int, va_preds, target_names=["Spoof", "Genuine"], zero_division=0))

    # Video-level evaluation on held-out validation videos using first 2 frames (exact WebApp flow)
    print("Held-out video-level check (first 2 frames per video):")
    video_correct = 0
    for rec in val_records:
        cap = cv2.VideoCapture(rec["path"])
        frames = []
        while len(frames) < 2:
            ret, frame = cap.read()
            if not ret:
                break
            if frame is not None and frame.size > 0:
                frames.append(preprocess_frame(frame))
        cap.release()
        if len(frames) == 2:
            prob = model.predict(
                [np.expand_dims(frames[0], 0), np.expand_dims(frames[1], 0)],
                verbose=0,
            )[0]
            pred = int(np.argmax(prob))
            is_ok = pred == rec["label"]
            video_correct += int(is_ok)
            pred_name = "Spoof" if pred == 0 else "Genuine"
            true_name = "Spoof" if rec["label"] == 0 else "Genuine"
            print(
                f"  [{rec['category']}] {rec['filename']} -> "
                f"True={true_name}, Pred={pred_name} ({prob[pred]*100:.2f}%)"
            )
    print(f"Held-out video accuracy (first 2 frames): {video_correct}/{len(val_records)}")

    model.save(MODEL_SAVE_PATH)
    print(f"\nSaved complete model to: {MODEL_SAVE_PATH} ({os.path.getsize(MODEL_SAVE_PATH):,} bytes)")

    # Verify reload works cleanly
    reloaded = keras.models.load_model(MODEL_SAVE_PATH)
    print("Reload verification passed. Inputs:", [i.shape for i in reloaded.inputs], "Outputs:", [o.shape for o in reloaded.outputs])


if __name__ == "__main__":
    main()
