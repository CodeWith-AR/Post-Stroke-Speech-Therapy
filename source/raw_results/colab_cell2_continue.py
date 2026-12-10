# ==============================================================================
# CELL 2 — CONTINUE WITHOUT RE-EXTRACTING DATA!
# Paste into a NEW cell right below Cell 1 (DO NOT restart runtime).
#
# Why Cell 1 errored:
#   Training with unroll=False emitted FlexTensorListReserve, which TF 2.21's
#   built-in TFLite Interpreter rejects without the heavy Flex delegate.
#
# Fix here (much better for your paper & Android app!):
#   1. Reuses X, y, speakers, durations, raw_frames (and already-trained m_v1!)
#      already in Colab RAM — saves ~6 minutes!
#   2. Trains fast with unroll=False, then copies weights to an unroll=True
#      clone for PURE TFLITE_BUILTINS export (ZERO Flex ops required!).
# ==============================================================================

assert "X" in globals() and "y" in globals(), "Run Cell 1 extraction first (X not in RAM)."

def export_pure_tflite(trained_model, build_unrolled_fn, model_tag, X_eval, y_eval, y_mean=0.0, y_std=1.0, normalized=True):
    try:
        export_model = build_unrolled_fn()
        # Trigger weight creation then copy exact trained weights
        T, F = X_eval.shape[1], X_eval.shape[2]
        _ = export_model(np.zeros((1, T, F), dtype=np.float32), training=False)
        export_model.set_weights(trained_model.get_weights())

        saved_dir = f"{model_tag}_pure_savedmodel"
        tflite_path = f"{model_tag}_pure.tflite"
        export_model.export(saved_dir)

        converter = tf.lite.TFLiteConverter.from_saved_model(saved_dir)
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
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
            "tflite_status": "pure_tflite_builtins_ok",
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
    except Exception as e:
        print(f"⚠️ TFLite export/eval failed for {model_tag}: {e}")
        return {"tflite_status": f"failed: {e}"}, None


# ------------------------------------------------------------------------------
# [1] EXPORT ALREADY-TRAINED Baseline Uni-GRU(64) (no retraining needed!)
# ------------------------------------------------------------------------------
print("\n[1] Exporting already-trained Baseline Uni-GRU(64) to Pure TFLite Builtins...")
def build_v1_unrolled():
    return Sequential([
        Input(batch_shape=(1, 120, 13)),
        Masking(mask_value=0.0),
        GRU(64, activation="tanh", recurrent_activation="sigmoid", reset_after=False, unroll=True),
        Dense(32, activation="relu"),
        Dense(1, activation="linear"),
    ])

tflite_v1, tflite_pred_v1 = export_pure_tflite(
    m_v1, build_v1_unrolled, "baseline_unigru64", X_te_v1, y_te, normalized=False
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
print("Baseline Uni-GRU64 TFLite:", tflite_v1.get("tflite_metrics"), "| Size KB:", tflite_v1.get("tflite_size_kb"), "| Latency ms:", tflite_v1.get("latency_ms_mean"))


# ------------------------------------------------------------------------------
# [2] COMPETING BASELINE — Bi-LSTM(128), 39-dim MFCC+D+DD, MAX_LEN=200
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

def build_lstm_unrolled():
    return Sequential([
        Input(batch_shape=(1, MAX_LEN, FEATURES)),
        Masking(mask_value=0.0),
        Bidirectional(LSTM(128, activation="tanh", recurrent_activation="sigmoid", recurrent_dropout=0.0, unroll=True)),
        Dense(64, activation="relu"),
        Dense(1, activation="linear"),
    ])

tflite_lstm, tflite_pred_lstm = export_pure_tflite(
    m_lstm, build_lstm_unrolled, "competing_bilstm128", X_te, y_te, y_mean=y_mean_r, y_std=y_std_r, normalized=True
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
print("Competing Bi-LSTM128 TFLite:", tflite_lstm.get("tflite_metrics"), "| Size KB:", tflite_lstm.get("tflite_size_kb"), "| Latency ms:", tflite_lstm.get("latency_ms_mean"))


# ------------------------------------------------------------------------------
# [3] PROPOSED MODEL — Bi-GRU(128), 39-dim MFCC+D+DD, MAX_LEN=200 (Random Split)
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

def build_gru_unrolled():
    return Sequential([
        Input(batch_shape=(1, MAX_LEN, FEATURES)),
        Masking(mask_value=0.0),
        Bidirectional(GRU(128, activation="tanh", recurrent_activation="sigmoid", reset_after=False, recurrent_dropout=0.0, unroll=True)),
        Dense(64, activation="relu"),
        Dense(1, activation="linear"),
    ])

tflite_gru_r, tflite_pred_gru_r = export_pure_tflite(
    m_gru_r, build_gru_unrolled, "proposed_bigru128_random", X_te, y_te, y_mean=y_mean_r, y_std=y_std_r, normalized=True
)
max_parity_diff = (
    round(float(np.max(np.abs(pred_gru_r - tflite_pred_gru_r))), 7)
    if tflite_pred_gru_r is not None else None
)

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
    "keras_tflite_max_abs_diff": max_parity_diff,
    "length_bins": length_bin_metrics(y_te, pred_gru_r),
    "ablation_13mfcc_zeropadded_metrics": compute_metrics(y_te, pred_gru_r_13only),
    **tflite_gru_r,
}
results["history"]["Proposed_BiGRU128_RandomSplit"] = {k: [round(float(x), 5) for x in v] for k, v in h_gru_r.history.items()}
print("Proposed Bi-GRU128 (Random) Keras:", results["models"]["Proposed_BiGRU128_39Feat_RandomSplit"]["keras_metrics"])
print("Proposed Bi-GRU128 (Random) TFLite:", tflite_gru_r.get("tflite_metrics"), "| Max diff:", max_parity_diff, "| Size KB:", tflite_gru_r.get("tflite_size_kb"))
print("Ablation (13-MFCC zero-padded ch 13..38):", results["models"]["Proposed_BiGRU128_39Feat_RandomSplit"]["ablation_13mfcc_zeropadded_metrics"])


# ------------------------------------------------------------------------------
# [4] PROPOSED MODEL — Bi-GRU(128) ON STRICT SPEAKER-DISJOINT SPLIT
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
# [5] SAVE ARTIFACTS FOR IEEE FIGURES & PRINT JSON SUMMARY
# ------------------------------------------------------------------------------
with open("paper_eval_results.json", "w") as f:
    json.dump(results, f, indent=2)

pd.DataFrame({
    "y_true_random": y_te,
    "pred_unigru64": pred_v1,
    "pred_bilstm128": pred_lstm,
    "pred_bigru128_keras": pred_gru_r,
    "pred_bigru128_tflite": tflite_pred_gru_r if tflite_pred_gru_r is not None else np.full_like(y_te, np.nan),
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
