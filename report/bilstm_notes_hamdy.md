# M6 — Notes for Hamdy: Bi-LSTM final run

## Choices made

- Dropout: **0.2**. The M4 sweep was waived (agreed deviation); only the
  config default was evaluated, so `bilstm_dropout_validation.csv` has one row.
- Best weights: **restored**. `EarlyStopping(monitor="val_accuracy", patience=5,
  restore_best_weights=True)` and `ModelCheckpoint(save_best_only=True)` were both used.
  Predictions therefore come from the epoch with the best validation accuracy.
- Seed: **42**. Architecture: Table 1 stack, frozen embeddings,
  ReLU on the 16-unit dense layers, softmax output. Keras 3.16's RNN/Bidirectional
  layers report `supports_masking=False` and drop the padding mask (verified), so the
  model processes the 512-length padded sequences directly, as Algorithm 1 specifies.
- Optimizer: Adam, lr 0.001; loss: categorical cross-entropy;
  batch size 64; max 100 epochs.

## Run facts

- Training stopped after **14** epoch(s) (early stopping fired).
- Best epoch: **9**, with validation accuracy **0.7989**
  and validation loss **0.5837**.
- Training run time: **186.2 s**.
- Test accuracy: **0.7904**; test macro F1: **0.6335**.
- TensorFlow 2.22.0; Keras 3.16.0;
  GPUs: none (CPU).

## Model size (agreed 14,012 vocabulary)

- Embedding: **1,401,200** non-trainable
  (Table 1's 2,000,000 assumes a 20,000-word vocabulary).
- BiLSTM-1: **34,048**; BiLSTM-2: **10,368**.
- Total: **1,446,467**; trainable: **45,267**.

## Deviations to state in the report

1. `config.VOCAB_SIZE = 14012` (actual L-HSAB vocabulary), so the embedding is
   1,401,200 parameters instead of 2,000,000.
2. No dropout sweep; dropout fixed at 0.2.
3. Paper used Davidson/GloVe; this project uses L-HSAB/AraVec.

## Files

- `results/bilstm_history.csv` — per-epoch training/validation history.
- `results/bilstm_test_predictions.csv` — id, text, true/predicted label, 3 probabilities.
- `results/bilstm_test_metrics.csv` — accuracy + macro/micro precision/recall/F1.
- `results/bilstm_confusion_matrix.csv` — 3×3 confusion matrix.
- `results/bilstm_dropout_validation.csv` — the single-row M4 table.
- `results/bilstm_best.keras` / `results/bilstm_best.weights.h5` — best-validation model.
- `results/bilstm_run_info.json` — all settings and run facts.
- `results/figures/bilstm_training.png` — accuracy/loss curves.

M7 (class weights / 3 seeds) was skipped as agreed.
