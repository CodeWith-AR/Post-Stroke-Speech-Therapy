# Colab Training Sessions & Outputs (Provided Verbatim by Author)

## Session Summary Extracted from Author Logs

### Dataset
- Source: LibriTTS `dev-clean` (`dev-clean.tar.gz`, 1.29 GB via Google Drive `1YFnSYLe2kpPmIs8x3NxFWZD01YNEU8gV`)
- Total utterances extracted: **5,716**
- Sampling rate: **16,000 Hz**
- Train / Test split: **80% / 20%** (`test_size=0.2`, `random_state=42`) -> 4,572 train / 1,144 test samples
- Target label: `label = len(text.split())` (utterance word count from `.trans.tsv` `normalized_text`)

---

### Iteration 1 (Baseline — Plain MFCC + Unidirectional GRU)
- Features: `N_MFCC = 13`, `MAX_LEN = 120` -> input shape `(120, 13)`
- Target normalization: None (raw word count)
- Model: `Input(120, 13)` -> `Masking(0.0)` -> `GRU(64, activation='tanh', recurrent_activation='sigmoid', reset_after=False, unroll=True)` -> `Dense(32, relu)` -> `Dense(1, linear)`
- Training: `optimizer='adam'`, `loss='mse'`, `metrics=['mae']`, `epochs=10`, `batch_size=32`
- Export: `gru_speech_model.keras` -> `gru_speech_model_saved` -> `speech_model.tflite` (`TFLITE_BUILTINS` + `SELECT_TF_OPS`, `_experimental_lower_tensor_list_ops = False`)
- **TFLite Evaluation Output:**
  - Expected input shape: `[1, 120, 13]`, Output shape: `[1, 1]`
  - **TFLite Test MAE: `7.311355`**
  - Sample predictions:
    - True: 15.0 | Predicted: 23.03
    - True: 10.0 | Predicted: 8.01
    - True: 13.0 | Predicted: 14.80
    - True: 15.0 | Predicted: 24.88
    - True: 37.0 | Predicted: 10.33

---

### Iteration 2 (Improved — 39-dim MFCC+Delta+Delta2 + Bidirectional GRU + Huber Loss + Label Normalization)
- Features: 13 MFCC + 13 Delta + 13 Delta-Delta (`FEATURES = 39`), `MAX_LEN = 200` -> shape `(5716, 200, 39)`
- Target normalization: Z-score using training mean/std (`(y - y_mean) / y_std`)
- Model (`145,537` total trainable params, `568.50 KB`):
  - `Masking(0.0)`: `(None, 200, 39)` -> 0 params
  - `Bidirectional(GRU(128, reset_after=False, recurrent_dropout=0.0))`: `(None, 256)` -> 129,024 params
  - `Dense(64, relu)`: `(None, 64)` -> 16,448 params
  - `Dense(1)`: `(None, 1)` -> 65 params
- Training: `optimizer='adam'`, `loss=Huber()`, `metrics=['mae']`, `epochs=50`, `batch_size=32`, `EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)`
- Epoch log (stopped at Epoch 12; best `val_loss` at Epoch 7 = `0.1698`, `val_mae` = `0.4352`):
  - Epoch 1: loss 0.2401, mae 0.5395, val_loss 0.2109, val_mae 0.4942
  - Epoch 2: loss 0.1895, mae 0.4708, val_loss 0.2025, val_mae 0.4814
  - Epoch 3: loss 0.1664, mae 0.4318, val_loss 0.1850, val_mae 0.4655
  - Epoch 4: loss 0.1528, mae 0.4103, val_loss 0.1908, val_mae 0.4634
  - Epoch 5: loss 0.1415, mae 0.3933, val_loss 0.1820, val_mae 0.4528
  - Epoch 6: loss 0.1283, mae 0.3690, val_loss 0.1707, val_mae 0.4404
  - Epoch 7: loss 0.1207, mae 0.3564, val_loss 0.1698, val_mae 0.4352 (best)
  - Epoch 8: loss 0.1082, mae 0.3363, val_loss 0.1793, val_mae 0.4495
  - Epoch 9: loss 0.1051, mae 0.3308, val_loss 0.1727, val_mae 0.4479
  - Epoch 10: loss 0.0991, mae 0.3242, val_loss 0.1757, val_mae 0.4461
  - Epoch 11: loss 0.0936, mae 0.3151, val_loss 0.1727, val_mae 0.4481
  - Epoch 12: loss 0.0831, mae 0.2964, val_loss 0.1777, val_mae 0.4466
- **Keras De-normalized Test MAE: `5.5457745`**
- Sample predictions:
  - True: 15.0 | Predicted: 10.51
  - True: 10.0 | Predicted: 8.74
  - True: 13.0 | Predicted: 17.03
  - True: 15.0 | Predicted: 17.29
  - True: 37.0 | Predicted: 19.42
- Exported as: `improved_model.keras`, `improved_model.tflite` (and re-saved as `final_wordcount_model.keras` / `final_wordcount_model.tflite`)

---

### Iteration 3 (Final Cleaned Pipeline — 39-dim MFCC+Delta+Delta2 + Bi-GRU with `unroll=True` + Verified TFLite De-normalization)
- Same dataset `(5716, 200, 39)`, same architecture (`145,537` params, `568.50 KB`), adding `unroll=True` on `GRU(128)` for clean TFLite export + fixed TFLite de-normalization evaluation.
- Epoch log (stopped at Epoch 11; best `val_loss` at Epoch 6 = `0.1607`, `val_mae` = `0.4158`):
  - Epoch 1: loss 0.2430, mae 0.5445, val_loss 0.1881, val_mae 0.4641
  - Epoch 2: loss 0.1863, mae 0.4618, val_loss 0.1783, val_mae 0.4499
  - Epoch 3: loss 0.1713, mae 0.4399, val_loss 0.1699, val_mae 0.4318
  - Epoch 4: loss 0.1583, mae 0.4199, val_loss 0.1846, val_mae 0.4746
  - Epoch 5: loss 0.1478, mae 0.4019, val_loss 0.1891, val_mae 0.4852
  - Epoch 6: loss 0.1326, mae 0.3812, val_loss 0.1607, val_mae 0.4158 (best)
  - Epoch 7: loss 0.1233, mae 0.3646, val_loss 0.1803, val_mae 0.4540
  - Epoch 8: loss 0.1230, mae 0.3649, val_loss 0.1687, val_mae 0.4291
  - Epoch 9: loss 0.1112, mae 0.3460, val_loss 0.1699, val_mae 0.4248
  - Epoch 10: loss 0.1037, mae 0.3334, val_loss 0.1649, val_mae 0.4155
  - Epoch 11: loss 0.0946, mae 0.3167, val_loss 0.1686, val_mae 0.4227
- **Keras De-normalized Test MAE: `5.317177`**
- **TFLite De-normalized Test MAE: `5.3171773`** (exact numerical parity with Keras!)
- TFLite Input shape: `[1, 200, 39]`, Output shape: `[1, 1]`
- Sample Keras & TFLite predictions (identical):
  - True: 9.0 | Predicted: 10.67
  - True: 5.0 | Predicted: 14.85
  - True: 10.0 | Predicted: 13.17
  - True: 19.0 | Predicted: 21.64
  - True: 22.0 | Predicted: 28.21
- Saved artifacts: `wordcount_gru_model.keras`, `wordcount_gru_model_savedmodel/`, `wordcount_gru_model.tflite`
