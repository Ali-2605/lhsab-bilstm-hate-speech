# M1 — Notes on Mohbey et al. (2025), §3–§4, Table 1 and Algorithm 1

Source: `paper/mohbey2025_bilstm_hate_speech_fulltext.md` (JISTaP 13(1), 51–69).

## 1. What the model does

Three-way tweet classification into **hate speech / offensive / neither**. The paper's
model is a stacked Bi-LSTM with frozen pre-trained embeddings and a small dense head.

## 2. Table 1 architecture (paper numbers)

| # | Layer (paper name) | Output shape | Params | Calculation |
|---|---|---|---|---|
| 1 | `embedding` (Embedding) | (None, None, 100) | 2,000,000 | 20,000 × 100, non-trainable |
| 2 | `dropout` | (None, None, 100) | 0 | |
| 3 | `bidirectional` (BiLSTM, 32 units/direction) | (None, None, 64) | 34,048 | 2 × 4 × ((100+32)×32 + 32) |
| 4 | `dropout_1` | (None, None, 64) | 0 | |
| 5 | `bidirectional_1` (BiLSTM, 16 units/direction) | (None, 32) | 10,368 | 2 × 4 × ((64+16)×16 + 16) |
| 6 | `dropout_2` | (None, 32) | 0 | |
| 7 | `dense` | (None, 16) | 528 | 32 × 16 + 16 |
| 8 | `dropout_3` | (None, 16) | 0 | |
| 9 | `dense_1` | (None, 16) | 272 | 16 × 16 + 16 |
| 10 | `dropout_4` | (None, 16) | 0 | |
| 11 | `dense_2` (softmax) | (None, 3) | 51 | 16 × 3 + 3 |

Paper totals: **2,045,267** total, **45,267** trainable, **2,000,000** non-trainable.

Key detail: the second BiLSTM has `return_sequences=False`, which is why its output is
`(None, 32)` and why `dense` has 528 (32 × 16 + 16) rather than 512 × 16 + 16 parameters.

## 3. Training settings (paper, §3.3 and §4.3)

| Setting | Value |
|---|---|
| Embedding dimension | 100 |
| Max features / vocabulary | 20,000 |
| Max sequence length | 512 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | Categorical cross-entropy |
| Batch size | 64 |
| Max epochs | 100 |
| Early stopping | `val_accuracy`, patience 5 |
| Output | Softmax, 3 classes |
| Split | 80% train / 20% test, then 20% of the remainder for validation → 64/16/20 |

Algorithm 1: tokenize → remove punctuation → remove stopwords → pad to `MAX_LEN` →
look up embeddings from `W` → build Bi-LSTM → train on `Tr` → validate on `Tv` → test on `Ts`.

## 4. Details the paper leaves unspecified (assumptions used here)

| Detail | Assumption |
|---|---|
| Dropout rate | Not stated; `config.DROPOUT = 0.2` |
| Dense activations | ReLU on both 16-unit layers; softmax on the 3-unit output |
| Padding mask | Keras 3.16's RNN/Bidirectional layers set `supports_masking=False` and drop the mask (verified empirically), so no mask is used; the model processes the padded 512-length sequences, matching Algorithm 1's padding step |
| Input shape | `(None, None, ...)` in Table 1 implies variable-length input; build with `Input(shape=(None,))` and pad each batch to 512 |
| Embedding trainability | Table 1 marks them non-trainable, despite §3.3.1 saying they "may be fine-tuned"; Table 1 wins |
| Class names | Project order `normal, abusive, hate`; paper's prose uses hate/offensive/neither |

## 5. Project data (L-HSAB), not the paper's Davidson data

- Raw: 5,846 tweets; after removing conflicting/duplicate tweets: 5,750.
- Splits: train 3,680 / validation 920 / test 1,150, stratified, seed 42.
- Label counts (train / val / test):
  - normal: 2,288 / 572 / 715
  - abusive: 1,095 / 274 / 342
  - hate: 297 / 74 / 93
- Vocabulary: 14,012 = 14,010 cleaned train words + padding + `[UNK]`.
- Embeddings: AraVec Twitter unigram CBOW, 100-d, 91.3% word coverage.
- The paper used Davidson et al. (24,802 English tweets) + GloVe; this project uses
  Arabic L-HSAB + AraVec. The architecture is reproduced; the data/embedding choice differs.

## 6. Agreed deviations from Table 1

1. **`VOCAB_SIZE = 14012`** (the actual L-HSAB train vocabulary) instead of 20,000.
   - Embedding: 14,012 × 100 = **1,401,200** non-trainable (paper: 2,000,000).
   - Total: **1,446,467** (paper: 2,045,267); trainable: **45,267** (same).
2. **No dropout sweep.** Only `config.DROPOUT = 0.2` is evaluated, so the M4 table has
   one row instead of 2–3.
3. Paper data/embeddings differ from the project data (see §5).
4. Unspecified details are handled as in §4.

## 7. Output format (A6, agreed)

`results/bilstm_test_predictions.csv` columns:
`id, text, true_label, predicted_label, p_normal, p_abusive, p_hate`.
