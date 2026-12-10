# ==============================================================================
# PUBLICATION-GRADE EVALUATION CELL — POST-STROKE SPEECH THERAPY PAPER
# Runs in Google Colab (~4–5 min on T4 GPU: Runtime -> Change runtime type -> T4 GPU)
#
# What this produces for your IEEE / HEC Research Paper:
#   1. Exact LibriTTS dev-clean dataset statistics (speakers, hours, word counts)
#   2. Controlled model comparison (MAE, RMSE, R^2, Pearson r, Params, TFLite KB, Latency ms):
#        - Mean Baseline (Zero-R)
#        - Baseline Uni-GRU-64 (13 MFCC, MAX_LEN=120, MSE)         [Your Iter. 1]
#        - Competing Bi-LSTM-128 (39-dim MFCC+D+DD, MAX_LEN=200)   [Architecture Baseline]
#        - Proposed Bi-GRU-128 (39-dim MFCC+D+DD, MAX_LEN=200)     [Random Utterance Split]
#        - Proposed Bi-GRU-128 (39-dim MFCC+D+DD, MAX_LEN=200)     [Speaker-Disjoint Split]
#   3. Feature-mismatch ablation (39-dim full vs. 13-MFCC zero-padded — quantifies Dart skew)
#   4. Per-utterance-length error breakdown (Short 1-10, Medium 11-20, Long >20 words)
#   5. Exact Keras vs. TFLite parity check + CPU single-sample inference latency benchmark
#   6. Downloads `paper_eval_results.json` & `paper_predictions.csv` for Phase 4 IEEE plots
# ==============================================================================

!pip install -q gdown librosa tensorflow pandas scikit-learn scipy

import os
import json
import time
import tarfile
import warnings
import numpy as np
import pandas as pd
import librosa
import tensorflow as tf
from scipy.stats import pearsonr
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Masking, GRU, LSTM, Bidirectional, Dense
from tensorflow.keras.callbacks import EarlyStopping

warnings.filterwarnings("ignore")

# Reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("TensorFlow version:", tf.__version__)
print("GPUs available:", tf.config.list_physical_devices("GPU"))

# ------------------------------------------------------------------------------
# 1. DOWNLOAD & EXTRACT LIBRITTS dev-clean (skips if already present)
# ------------------------------------------------------------------------------
import gdown

FILE_ID = "1YFnSYLe2kpPmIs8x3NxFWZD01YNEU8gV"
ARCHIVE_PATH = "dev-clean.tar.gz"
DATA_DIR = "LibriTTS/dev-clean"

if not os.path.exists(DATA_DIR):
    if not os.path.exists(ARCHIVE_PATH):
        print("Downloading LibriTTS dev-clean...")
        gdown.download(f"https://drive.google.com/uc?id={FILE_ID}", ARCHIVE_PATH, quiet=False)
    print("Extracting archive...")
    with tarfile.open(ARCHIVE_PATH, "r:gz") as tar:
        tar.extractall()
print("Dataset ready at:", DATA_DIR)

# ------------------------------------------------------------------------------
# 2. SINGLE-PASS FEATURE EXTRACTION (39-dim MFCC + Delta + Delta2, MAX_LEN=200)
# ------------------------------------------------------------------------------
SR = 16000
N_MFCC = 13
MAX_LEN = 200
FEATURES = N_MFCC * 3

X_list, y_list, speakers_list, durations_list, raw_frames_list = [], [], [], [], []

print("Extracting 39-dim acoustic features (MFCC + Delta + Delta-Delta)...")
t0 = time.time()

for speaker in sorted(os.listdir(DATA_DIR)):
    speaker_path = os.path.join(DATA_DIR, speaker)
    if not os.path.isdir(speaker_path):
        continue

    for chapter in sorted(os.listdir(speaker_path)):
        chapter_path = os.path.join(speaker_path, chapter)
        if not os.path.isdir(chapter_path):
            continue

        trans_file = next(
            (os.path.join(chapter_path, f) for f in os.listdir(chapter_path) if f.endswith(".trans.tsv")),
            None,
        )
        if trans_file is None:
            continue

        try:
            df = pd.read_csv(trans_file, sep="\t", header=None)
            if df.shape[1] == 3:
                df.columns = ["id", "original_text", "normalized_text"]
            elif df.shape[1] == 2:
                df.columns = ["id", "normalized_text"]
            else:
                continue
        except Exception:
            continue

        for _, row in df.iterrows():
            file_id = str(row["id"])
            text = str(row["normalized_text"])
            wav_path = os.path.join(chapter_path, file_id + ".wav")
            if not os.path.exists(wav_path):
                continue

            try:
                audio, sr = librosa.load(wav_path, sr=SR)
                dur_sec = len(audio) / float(sr)

                mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
                delta = librosa.feature.delta(mfcc)
                delta2 = librosa.feature.delta(mfcc, order=2)
                feats = np.vstack([mfcc, delta, delta2]).T  # (T, 39)
                n_frames = len(feats)

                if n_frames < MAX_LEN:
                    pad = np.zeros((MAX_LEN - n_frames, FEATURES), dtype=np.float32)
                    feats = np.vstack((feats, pad))
                else:
                    feats = feats[:MAX_LEN]

                X_list.append(feats)
                y_list.append(len(text.split()))
                speakers_list.append(speaker)
                durations_list.append(dur_sec)
                raw_frames_list.append(n_frames)
            except Exception:
                continue

X = np.array(X_list, dtype=np.float32)
y = np.array(y_list, dtype=np.float32)
speakers = np.array(speakers_list)
durations = np.array(durations_list, dtype=np.float32)
raw_frames = np.array(raw_frames_list, dtype=np.int32)

print(f"Extraction finished in {time.time() - t0:.1f}s -> X={X.shape}, y={y.shape}")

dataset_stats = {
    "dataset_name": "LibriTTS dev-clean",
    "num_utterances": int(len(X)),
    "num_speakers": int(len(np.unique(speakers))),
    "sample_rate_hz": SR,
    "total_duration_hours": round(float(durations.sum() / 3600.0), 3),
    "duration_sec_mean": round(float(durations.mean()), 3),
    "duration_sec_std": round(float(durations.std()), 3),
    "duration_sec_min": round(float(durations.min()), 3),
    "duration_sec_max": round(float(durations.max()), 3),
    "word_count_mean": round(float(y.mean()), 3),
    "word_count_std": round(float(y.std()), 3),
    "word_count_median": round(float(np.median(y)), 3),
    "word_count_min": int(y.min()),
    "word_count_max": int(y.max()),
    "pct_truncated_at_120_frames": round(float((raw_frames > 120).mean() * 100.0), 2),
    "pct_truncated_at_200_frames": round(float((raw_frames > 200).mean() * 100.0), 2),
}

# ------------------------------------------------------------------------------
# 3. HELPER FUNCTIONS: METRICS, TFLITE EXPORT & LATENCY BENCHMARK
# ------------------------------------------------------------------------------
def compute_metrics(y_true, y_pred):
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    r_val, p_val = pearsonr(y_true, y_pred) if np.std(y_pred) > 1e-8 else (0.0, 1.0)
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": round(r2, 4),
        "pearson_r": round(float(r_val), 4),
    }

def length_bin_metrics(y_true, y_pred):
    bins = [
        ("short_1_to_10", (y_true >= 1) & (y_true <= 10)),
        ("medium_11_to_20", (y_true >= 11) & (y_true <= 20)),
        ("long_over_20", y_true > 20),
    ]
    out = {}
    for name, mask in bins:
        if mask.sum() > 0:
            out[name] = {
                "count": int(mask.sum()),
                "mae": round(float(mean_absolute_error(y_true[mask], y_pred[mask])), 4),
                "rmse": round(float(np.sqrt(mean_squared_error(y_true[mask], y_pred[mask]))), 4),
            }
    return out

def export_and_eval_tflite(model, model_tag, X_eval, y_eval, y_mean=0.0, y_std=1.0, normalized=True):
    saved_dir = f"{model_tag}_savedmodel"
    tflite_path = f"{model_tag}.tflite"
    model.export(saved_dir)

    converter = tf.lite.TFLiteConverter.from_saved_model(saved_dir)
    converter.target_spec.supported_ops = [
        tf.lite.OpsSet.TFLITE_BUILTINS,
        tf.lite.OpsSet.SELECT_TF_OPS,
    ]
    converter._experimental_lower_tensor_list_ops = False
    tflite_bytes = converter.convert()
    with open(tflite_path, "wb") as f:
        f.write(tflite_bytes)

    size_bytes = os.path.getsize(tflite_path)

    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]

    # Warmup (10 runs)
    sample0 = np.expand_dims(X_eval[0], axis=0).astype(np.float32)
    for _ in range(10):
        interpreter.set_tensor(in_det["index"], sample0)
        interpreter.invoke()

    # Full test-set inference + latency timing
    preds_raw = []
    latencies_ms = []
    for i in range(len(X_eval)):
        sample = np.expand_dims(X_eval[i], axis=0).astype(np.float32)
        t_start = time.perf_counter()
        interpreter.set_tensor(in_det["index"], sample)
        interpreter.invoke()
        out_val = interpreter.get_tensor(out_det["index"])[0][0]
        latencies_ms.append((time.perf_counter() - t_start) * 1000.0)
        preds_raw.append(out_val)

    preds = np.array(preds_raw, dtype=np.float32)
    if normalized:
        preds = preds * y_std + y_mean

    lat = np.array(latencies_ms)
    return {
        "tflite_file": tflite_path,
        "tflite_size_bytes": int(size_bytes),
        "tflite_size_kb": round(size_bytes / 1024.0, 2),
        "input_shape": [int(v) for v in in_det["shape"]],
        "output_shape": [int(v) for v in out_det["shape"]],
        "tflite_metrics": compute_metrics(y_eval, preds),
        "latency_ms_mean": round(float(lat.mean()), 3),
        "latency_ms_std": round(float(lat.std()), 3),
        "latency_ms_median": round(float(np.median(lat)), 3),
        "latency_ms_p95": round(float(np.percentile(lat, 95)), 3),
    }, preds

# ------------------------------------------------------------------------------
# 4. SPLITS: (A) RANDOM UTTERANCE SPLIT & (B) SPEAKER-DISJOINT SPLIT
# ------------------------------------------------------------------------------
idx_all = np.arange(len(X))
tr_idx, te_idx = train_test_split(idx_all, test_size=0.2, random_state=SEED)

gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
tr_spk_idx, te_spk_idx = next(gss.split(X, y, groups=speakers))

split_info = {
    "random_split": {
        "train_samples": int(len(tr_idx)),
        "test_samples": int(len(te_idx)),
        "train_speakers": int(len(np.unique(speakers[tr_idx]))),
        "test_speakers": int(len(np.unique(speakers[te_idx]))),
    },
    "speaker_disjoint_split": {
        "train_samples": int(len(tr_spk_idx)),
        "test_samples": int(len(te_spk_idx)),
        "train_speakers": int(len(np.unique(speakers[tr_spk_idx]))),
        "test_speakers": int(len(np.unique(speakers[te_spk_idx]))),
        "speaker_overlap": int(len(set(speakers[tr_spk_idx]) & set(speakers[te_spk_idx]))),
    },
}

results = {
    "dataset_stats": dataset_stats,
    "split_info": split_info,
    "models": {},
    "history": {},
}

X_tr, X_te = X[tr_idx], X[te_idx]
y_tr, y_te = y[tr_idx], y[te_idx]
y_mean_r, y_std_r = float(y_tr.mean()), float(y_tr.std())
y_tr_norm = (y_tr - y_mean_r) / y_std_r
y_te_norm = (y_te - y_mean_r) / y_std_r

# ------------------------------------------------------------------------------
# MODEL 0: MEAN BASELINE (ZERO-R)
# ------------------------------------------------------------------------------
mean_preds = np.full_like(y_te, y_mean_r)
results["models"]["Mean_Baseline_RandomSplit"] = {
    "params": 0,
    "keras_metrics": compute_metrics(y_te, mean_preds),
    "y_mean": round(y_mean_r, 4),
    "y_std": round(y_std_r, 4),
}
print("\n[0] Mean Baseline:", results["models"]["Mean_Baseline_RandomSplit"]["keras_metrics"])

# ------------------------------------------------------------------------------
# MODEL 1: ITERATION 1 BASELINE — Uni-GRU(64), 13 Static MFCCs, MAX_LEN=120, MSE
# ------------------------------------------------------------------------------
print("\n[1] Training Baseline Uni-GRU(64) [13 MFCC, MAX_LEN=120, MSE]...")
X_tr_v1 = X_tr[:, :120, :13]
X_te_v1 = X_te[:, :120, :13]

tf.keras.backend.clear_session()
tf.random.set_seed(SEED)
m_v1 = Sequential([
    Input(shape=(120, 13)),
    Masking(mask_value=0.0),
    GRU(64, activation="tanh", recurrent_activation="sigmoid", reset_after=False),
    Dense(32, activation="relu"),
    Dense(1, activation="linear"),
])
m_v1.compile(optimizer="adam", loss="mse", metrics=["mae"])
t_tr = time.time()
h_v1 = m_v1.fit(X_tr_v1, y_tr, validation_data=(X_te_v1, y_te), epochs=10, batch_size=32, verbose=1)
train_sec_v1 = round(time.time() - t_tr, 2)

pred_v1 = m_v1.predict(X_te_v1, verbose=0).flatten()
tflite_v1, tflite_pred_v1 = export_and_eval_tflite(
    m_v1, "baseline_unigru64", X_te_v1, y_te, normalized=False
)
results["models"]["Baseline_UniGRU64_13MFCC_RandomSplit"] = {
    "params": int(m_v1.count_params()),
    "train_time_sec": train_sec_v1,
    "epochs_run": len(h_v1.history["loss"]),
    "keras_metrics": compute_metrics(y_te, pred_v1),
    "length_bins": length_bin_metrics(y_te, pred_v1),
    **tflite_v1,
}
results["history"]["Baseline_UniGRU64"] = {k: [round(float(x), 5) for x in v] for k, v in h_v1.history.items()}
print("Baseline Uni-GRU64 Keras:", results["models"]["Baseline_UniGRU64_13MFCC_RandomSplit"]["keras_metrics"])
print("Baseline Uni-GRU64 TFLite:", tflite_v1["tflite_metrics"], "| Size KB:", tflite_v1["tflite_size_kb"])

# ------------------------------------------------------------------------------
# MODEL 2: COMPETING BASELINE — Bi-LSTM(128), 39-dim MFCC+D+DD, MAX_LEN=200, Huber
# ------------------------------------------------------------------------------
print("\n[2] Training Competing Bi-LSTM(128) [39-dim, MAX_LEN=200, Huber + Z-norm]...")
tf.keras.backend.clear_session()
tf.random.set_seed(SEED)
m_lstm = Sequential([
    Input(shape=(MAX_LEN, FEATURES)),
    Masking(mask_value=0.0),
    Bidirectional(LSTM(128, activation="tanh", recurrent_activation="sigmoid", recurrent_dropout=0.0)),
    Dense(64, activation="relu"),
    Dense(1, activation="linear"),
])
m_lstm.compile(optimizer="adam", loss=tf.keras.losses.Huber(), metrics=["mae"])
es_lstm = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
t_tr = time.time()
h_lstm = m_lstm.fit(
    X_tr, y_tr_norm, validation_data=(X_te, y_te_norm),
    epochs=50, batch_size=32, callbacks=[es_lstm], verbose=1,
)
train_sec_lstm = round(time.time() - t_tr, 2)

pred_lstm = m_lstm.predict(X_te, verbose=0).flatten() * y_std_r + y_mean_r
tflite_lstm, tflite_pred_lstm = export_and_eval_tflite(
    m_lstm, "competing_bilstm128", X_te, y_te, y_mean=y_mean_r, y_std=y_std_r, normalized=True
)
results["models"]["Competing_BiLSTM128_39Feat_RandomSplit"] = {
    "params": int(m_lstm.count_params()),
    "train_time_sec": train_sec_lstm,
    "epochs_run": len(h_lstm.history["loss"]),
    "best_epoch": int(np.argmin(h_lstm.history["val_loss"]) + 1),
    "keras_metrics": compute_metrics(y_te, pred_lstm),
    "length_bins": length_bin_metrics(y_te, pred_lstm),
    **tflite_lstm,
}
results["history"]["Competing_BiLSTM128"] = {k: [round(float(x), 5) for x in v] for k, v in h_lstm.history.items()}
print("Competing Bi-LSTM128 Keras:", results["models"]["Competing_BiLSTM128_39Feat_RandomSplit"]["keras_metrics"])
print("Competing Bi-LSTM128 TFLite:", tflite_lstm["tflite_metrics"], "| Size KB:", tflite_lstm["tflite_size_kb"])

# ------------------------------------------------------------------------------
# MODEL 3: PROPOSED MODEL — Bi-GRU(128), 39-dim MFCC+D+DD, MAX_LEN=200 (Random Split)
# ------------------------------------------------------------------------------
print("\n[3] Training Proposed Bi-GRU(128) [39-dim, MAX_LEN=200, Random Split]...")
tf.keras.backend.clear_session()
tf.random.set_seed(SEED)
m_gru_r = Sequential([
    Input(shape=(MAX_LEN, FEATURES)),
    Masking(mask_value=0.0),
    Bidirectional(GRU(128, activation="tanh", recurrent_activation="sigmoid", reset_after=False, recurrent_dropout=0.0)),
    Dense(64, activation="relu"),
    Dense(1, activation="linear"),
])
m_gru_r.compile(optimizer="adam", loss=tf.keras.losses.Huber(), metrics=["mae"])
es_gru_r = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
t_tr = time.time()
h_gru_r = m_gru_r.fit(
    X_tr, y_tr_norm, validation_data=(X_te, y_te_norm),
    epochs=50, batch_size=32, callbacks=[es_gru_r], verbose=1,
)
train_sec_gru_r = round(time.time() - t_tr, 2)

pred_gru_r = m_gru_r.predict(X_te, verbose=0).flatten() * y_std_r + y_mean_r
tflite_gru_r, tflite_pred_gru_r = export_and_eval_tflite(
    m_gru_r, "proposed_bigru128_random", X_te, y_te, y_mean=y_mean_r, y_std=y_std_r, normalized=True
)
max_parity_diff = float(np.max(np.abs(pred_gru_r - tflite_pred_gru_r)))

# Feature-mismatch ablation: zero out Delta & Delta-Delta (channels 13..38) to quantify Dart skew
X_te_13only_padded = X_te.copy()
X_te_13only_padded[:, :, 13:] = 0.0
pred_gru_r_13only = m_gru_r.predict(X_te_13only_padded, verbose=0).flatten() * y_std_r + y_mean_r

results["models"]["Proposed_BiGRU128_39Feat_RandomSplit"] = {
    "params": int(m_gru_r.count_params()),
    "train_time_sec": train_sec_gru_r,
    "epochs_run": len(h_gru_r.history["loss"]),
    "best_epoch": int(np.argmin(h_gru_r.history["val_loss"]) + 1),
    "y_mean": round(y_mean_r, 4),
    "y_std": round(y_std_r, 4),
    "keras_metrics": compute_metrics(y_te, pred_gru_r),
    "keras_tflite_max_abs_diff": round(max_parity_diff, 7),
    "length_bins": length_bin_metrics(y_te, pred_gru_r),
    "ablation_13mfcc_zeropadded_metrics": compute_metrics(y_te, pred_gru_r_13only),
    **tflite_gru_r,
}
results["history"]["Proposed_BiGRU128_RandomSplit"] = {k: [round(float(x), 5) for x in v] for k, v in h_gru_r.history.items()}
print("Proposed Bi-GRU128 (Random) Keras:", results["models"]["Proposed_BiGRU128_39Feat_RandomSplit"]["keras_metrics"])
print("Proposed Bi-GRU128 (Random) TFLite:", tflite_gru_r["tflite_metrics"], "| Max diff:", max_parity_diff)
print("Ablation (13-MFCC zero-padded ch 13..38):", results["models"]["Proposed_BiGRU128_39Feat_RandomSplit"]["ablation_13mfcc_zeropadded_metrics"])

# ------------------------------------------------------------------------------
# MODEL 4: PROPOSED MODEL — Bi-GRU(128) ON STRICT SPEAKER-DISJOINT SPLIT
# ------------------------------------------------------------------------------
print("\n[4] Training Proposed Bi-GRU(128) [Speaker-Disjoint Unseen-Speaker Split]...")
X_tr_s, X_te_s = X[tr_spk_idx], X[te_spk_idx]
y_tr_s, y_te_s = y[tr_spk_idx], y[te_spk_idx]
y_mean_s, y_std_s = float(y_tr_s.mean()), float(y_tr_s.std())
y_tr_s_norm = (y_tr_s - y_mean_s) / y_std_s
y_te_s_norm = (y_te_s - y_mean_s) / y_std_s

tf.keras.backend.clear_session()
tf.random.set_seed(SEED)
m_gru_s = Sequential([
    Input(shape=(MAX_LEN, FEATURES)),
    Masking(mask_value=0.0),
    Bidirectional(GRU(128, activation="tanh", recurrent_activation="sigmoid", reset_after=False, recurrent_dropout=0.0)),
    Dense(64, activation="relu"),
    Dense(1, activation="linear"),
])
m_gru_s.compile(optimizer="adam", loss=tf.keras.losses.Huber(), metrics=["mae"])
es_gru_s = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
t_tr = time.time()
h_gru_s = m_gru_s.fit(
    X_tr_s, y_tr_s_norm, validation_data=(X_te_s, y_te_s_norm),
    epochs=50, batch_size=32, callbacks=[es_gru_s], verbose=1,
)
train_sec_gru_s = round(time.time() - t_tr, 2)

pred_gru_s = m_gru_s.predict(X_te_s, verbose=0).flatten() * y_std_s + y_mean_s
mean_preds_s = np.full_like(y_te_s, y_mean_s)

results["models"]["Mean_Baseline_SpeakerDisjoint"] = {
    "params": 0,
    "keras_metrics": compute_metrics(y_te_s, mean_preds_s),
}
results["models"]["Proposed_BiGRU128_39Feat_SpeakerDisjoint"] = {
    "params": int(m_gru_s.count_params()),
    "train_time_sec": train_sec_gru_s,
    "epochs_run": len(h_gru_s.history["loss"]),
    "best_epoch": int(np.argmin(h_gru_s.history["val_loss"]) + 1),
    "y_mean": round(y_mean_s, 4),
    "y_std": round(y_std_s, 4),
    "keras_metrics": compute_metrics(y_te_s, pred_gru_s),
    "length_bins": length_bin_metrics(y_te_s, pred_gru_s),
}
results["history"]["Proposed_BiGRU128_SpeakerDisjoint"] = {k: [round(float(x), 5) for x in v] for k, v in h_gru_s.history.items()}
print("Proposed Bi-GRU128 (Speaker-Disjoint) Keras:", results["models"]["Proposed_BiGRU128_39Feat_SpeakerDisjoint"]["keras_metrics"])

# ------------------------------------------------------------------------------
# 5. SAVE ARTIFACTS FOR IEEE FIGURES & PRINT JSON SUMMARY
# ------------------------------------------------------------------------------
with open("paper_eval_results.json", "w") as f:
    json.dump(results, f, indent=2)

pd.DataFrame({
    "y_true_random": y_te,
    "pred_unigru64": pred_v1,
    "pred_bilstm128": pred_lstm,
    "pred_bigru128_keras": pred_gru_r,
    "pred_bigru128_tflite": tflite_pred_gru_r,
    "pred_bigru128_13mfcc_zeropad": pred_gru_r_13only,
}).to_csv("paper_predictions_random.csv", index=False)

pd.DataFrame({
    "y_true_speaker_disjoint": y_te_s,
    "pred_bigru128_speaker_disjoint": pred_gru_s,
}).to_csv("paper_predictions_speaker_disjoint.csv", index=False)

print("\n=== PAPER_RESULTS_JSON_START ===")
print(json.dumps(results, indent=2))
print("=== PAPER_RESULTS_JSON_END ===")

try:
    from google.colab import files
    files.download("paper_eval_results.json")
    files.download("paper_predictions_random.csv")
    files.download("paper_predictions_speaker_disjoint.csv")
except Exception as e:
    print("Colab download skipped:", e)
