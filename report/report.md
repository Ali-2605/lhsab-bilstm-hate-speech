## Report

## Part 1: Review of the Original Research Paper

### 1.1 Paper citation

Mohbey, K. K., Agarwal, B., Kesswani, N., Sterjanov, M., Nikol, Y., & Vishnyakova, M. (2025). *Hate Speech Identification and Categorization on Social Media Using Bi-LSTM: An Information Science Perspective*. **Journal of Information Science Theory and Practice, 13**(1), 51–69. [https://doi.org/10.1633/JISTaP.2025.13.1.4](https://doi.org/10.1633/JISTaP.2025.13.1.4). [Full article](https://accesson.kr/jistap/v.13/1/51/55251)

### 1.2 Research task

The paper studies automated identification of harmful language in social-media text, with particular motivation around hate speech against women and the use of automatic labels for content moderation and information retrieval. Its neural-network experiments classify tweets into three categories: **hate speech**, **offensive language**, and **neither**. It compares CNN, LSTM, and Bi-LSTM models, and also evaluates conventional machine-learning classifiers.

The article's framing and experiments are not entirely consistent: its introduction focuses on misogyny, while its experiments use a general hate/offensive-language dataset; moreover, the conventional-classifier results are presented as a two-class task, whereas the deep-learning section and confusion matrices use three classes. Results for those different tasks should therefore be kept separate.

### 1.3 Dataset

The authors use the English-language Twitter dataset from Davidson et al. (2017), *[Automated Hate Speech Detection and the Problem of Offensive Language](https://doi.org/10.1609/icwsm.v11i1.14955)*. It was collected using terms from the Hatebase.org lexicon; CrowdFlower workers labeled tweets as hate speech, offensive language, or neither. The paper reports **24,802 labeled tweets**, following collection of approximately 25,000 tweets and removal of examples without majority agreement. It also notes the dataset's class imbalance: about 5% of tweets were labeled hate speech.

The dataset is not the L-HSAB dataset used in this project. The project transfers the approach to Arabic Levantine tweets and the three L-HSAB labels described in Part 2.

### 1.4 Model and method

The paper's main neural architecture is a stacked Bi-LSTM. Its first bidirectional LSTM has 32 units in each direction and returns the full sequence; its second has 16 units in each direction and returns the final representation. The concatenated bidirectional outputs are passed through two 16-unit dense layers and a three-unit Softmax output. Five Dropout layers appear in the architecture table.

The reported input pipeline tokenizes text, removes punctuation and stop words, limits the vocabulary to 20,000, pads sequences to 512 tokens, represents words with 100-dimensional pre-trained GloVe embeddings, and one-hot encodes the labels. Table 1 marks the embedding weights non-trainable. The paper reports categorical cross-entropy, Adam at learning rate 0.001, batch size 64, up to 100 epochs, and early stopping on validation accuracy with patience 5. The paper does **not** specify the Dropout rate or the activation functions of the two hidden dense layers; it does describe a Softmax classifier for the output.

### 1.5 Results

Table 4 reports the following deep-learning test results:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| CNN | 85.031% | 84.908% | 85.164% | 85.034% |
| LSTM | 89.146% | 88.824% | 89.405% | 89.108% |
| **Bi-LSTM** | **89.449%** | **89.246%** | **89.608%** | **89.424%** |

Among these three deep-learning models, Bi-LSTM has the best reported test accuracy and F1-score. The paper also reports 94.654% overall accuracy for XGBoost among its conventional classifiers. That result belongs to the paper's separate two-class classifier experiment and is not directly comparable with the three-class Bi-LSTM result. Table 4 does not clearly state the averaging convention for its precision, recall, and F1 values, so the reported values are reproduced here without assigning them a macro or micro interpretation.

### 1.6 Relevance to this project

This project uses the paper's stacked Bi-LSTM design and training setup as a reference, but applies it to L-HSAB rather than the English Davidson dataset. It uses Arabic AraVec embeddings instead of GloVe and Arabic-specific text cleaning. Differences in language, dataset, and effective vocabulary mean the paper's scores are reference results, not a directly controlled benchmark for our implementation.

## Part 2: Dataset

### Dataset and source

This project uses **L-HSAB** (Levantine Hate Speech and Abusive Language), a collection of Syrian and Lebanese political tweets originally posted between March 2018 and February 2019. The dataset was collected from Twitter and annotated as *normal*, *abusive*, or *hate*.

- **Original dataset size:** 5,846 tweets.
- **Dataset repository:** [Hala-Mulki/L-HSAB-First-Arabic-Levantine-HateSpeech-Dataset](https://github.com/Hala-Mulki/L-HSAB-First-Arabic-Levantine-HateSpeech-Dataset)
- **Dataset paper:** Mulki, H., Haddad, H., Bechikh Ali, C., & Alshabani, H. (2019). *L-HSAB: A Levantine Twitter Dataset for Hate Speech and Abusive Language*. In *Proceedings of the Third Workshop on Abusive Language Online*, pp. 111–118. [ACL Anthology](https://aclanthology.org/W19-3512/) · [DOI](https://doi.org/10.18653/v1/W19-3512)

### Class distribution

| Class | Tweets | Share |
|---|---:|---:|
| Normal | 3,650 | 62.4% |
| Abusive | 1,728 | 29.6% |
| Hate | 468 | 8.0% |
| **Total** | **5,846** | **100.0%** |

### Representative examples

The following are examples from the original dataset, shown in Arabic with their dataset labels.

| Label | Example |
|---|---|
| Normal | صديقي انت ابن جامعه اللعبه اكبر من داعش اللعبه سنيه شيعية واعادة توزيع ديموغرافي بسوريا |
| Abusive | الوزير جبران باسيل تاج راسك يا جربان ممنوع بعد اليوم المساس بمقدساتنا من ربنا والهنا يسوع المسيح |
| Hate | ما سمعنا جعاركم مبارح على القصف الإسرائيلي يلي اغتصب سماء سوريا ، نباح و عويل جيش ابو شحاطة وصل لقبرص |

### Project data splits

The original dataset contains 5,846 records. Before splitting, the data-preparation notebook removes tweets with conflicting labels and keeps only one copy of otherwise duplicated tweets, leaving **5,750** records for modeling. The stratified split saved by the project contains:

| Split | Records | Share of 5,750 |
|---|---:|---:|
| Training | 3,680 | 64% |
| Validation | 920 | 16% |
| Testing | 1,150 | 20% |
| **Total after duplicate handling** | **5,750** | **100%** |

These are the actual saved split sizes (`data/splits/train.csv`, `val.csv`, and `test.csv`), not estimates based on the original dataset total.

## Part 3: Preprocessing

The project applies the following cleaning steps in the requested order:

1. Remove URLs, mentions, retweet (`RT`) markers, numbers, English letters, and emoji.
2. Remove Arabic diacritics and tatweel.
3. Normalize Arabic letters:
   - ة → ه
   - ى → ي
   - أ، إ، آ → ا
4. Reduce repeated characters according to the project's AraVec-oriented normalization convention: reduce runs to at most two characters, then collapse doubled ي, ا, and و to one.
5. Remove punctuation, including Arabic punctuation.
6. Remove Arabic stop words using NLTK's Arabic stop-word list.
7. Collapse extra whitespace.

In the implementation, `src/data.py` also applies Unicode NFKC normalization and maps several additional Arabic letter variants (ڤ، ژ، چ، پ، گ، ٱ). Its Arabic-only character filter removes punctuation, numbers, English letters, and emoji together.

### Tokenization and model input

- **Stemming:** none.
- **Tokenization:** split on whitespace.
- **Vocabulary:** keep up to the 20,000 most frequent tokens.
- **Tokenizer fitting:** fit on cleaned training text only; then reuse it for validation and test data.
- **Sequence length:** pad or truncate each sequence to 512 tokens.
- **Padding side:** the paper only says "pad the sequence with zeros". The Bi-LSTM uses post-padding (zeros after the words, the `TextVectorization` default); its backward direction reads the real words last, so they are not lost behind the padding. The LSTM baseline uses pre-padding (zeros before the words, the `pad_sequences` default): a one-way LSTM that reads about 500 zeros after the words forgets them, and with post-padding the baseline predicted *normal* for every tweet.
- **Embedding coverage:** 12,797 of the 14,010 training words (91.3%) have an AraVec vector; the rest get a row of zeros.
- **Labels:** encode as three one-hot classes in the order *normal*, *abusive*, *hate*.

## Part 4: Architecture and Comparison with the Original Paper

### 4.1 Bi-LSTM architecture used in the project

The executed Bi-LSTM notebook implements the following sequence. The embedding matrix is frozen; the first Bi-LSTM returns a sequence so the second Bi-LSTM can process it.

```text
Input token IDs (512)
        │
Frozen AraVec embedding (14,012 × 100)
        │
Dropout (0.2)
        │
Bidirectional LSTM (32 units per direction; 64 sequence features)
        │
Dropout (0.2)
        │
Bidirectional LSTM (16 units per direction; 32 output features)
        │
Dropout (0.2)
        │
Dense (16, ReLU)
        │
Dropout (0.2)
        │
Dense (16, ReLU)
        │
Dropout (0.2)
        │
Dense (3, Softmax: normal / abusive / hate)
```

With the project's fitted vocabulary, the embedding matrix has 1,401,200 non-trainable parameters. The full model has **1,446,467 parameters**, of which 45,267 are trainable. The 14,012-token vocabulary consists of 14,010 words plus padding and the unknown-token entry. Although the paper specifies a 20,000-word maximum, the L-HSAB training vocabulary is smaller; the project uses the actual vocabulary size.

### 4.2 Original paper versus project implementation

| Setting | Original paper | Our implementation |
|---|---|---|
| Dataset and language | Davidson et al. Twitter dataset; English; 24,802 labeled tweets | L-HSAB; Arabic Levantine; 5,846 source records, 5,750 after duplicate/conflicting-label handling |
| Embedding type and dimensions | Pre-trained GloVe; 100 dimensions; Table 1 marks weights non-trainable | Pre-trained AraVec Twitter CBOW; 100 dimensions; frozen |
| Vocabulary size | Maximum 20,000 tokens | 14,012 total entries in the fitted vocabulary (14,010 words plus padding and unknown token) |
| Maximum sequence length | 512 tokens | 512 tokens |
| Padding side | Not specified ("pad the sequence with zeros") | Post-padding for the Bi-LSTM; pre-padding for the LSTM baseline (see Part 3) |
| Embedding coverage | Not reported | 91.3% of training words found in AraVec; missing words get zero vectors |
| Bi-LSTM layers | Two stacked layers: 32 units per direction, then 16 units per direction | Same: 32 units per direction, then 16 units per direction |
| Dense layers and activations | Two 16-unit dense layers; hidden activations not specified. Three-unit Softmax output | Two 16-unit ReLU layers; three-unit Softmax output |
| Dropout | Five Dropout layers; rate not reported | Five Dropout layers, each with rate 0.2 |
| Optimizer and learning rate | Adam, 0.001 | Adam, 0.001 |
| Batch size and epochs | Batch size 64; maximum 100 epochs | Batch size 64; maximum 100 epochs |
| Early stopping | Monitor validation accuracy; patience 5. Best-weight restoration is not specified in the paper | Monitor `val_accuracy`; patience 5; restore best weights and save the best-validation checkpoint |
| Data split proportions | Described as 80% training / 20% test, with validation set to 20% of the training portion; implied effective proportions 64% / 16% / 20% | 3,680 train / 920 validation / 1,150 test from 5,750 records: 64% / 16% / 20%, stratified |
| Reported Bi-LSTM test result | 89.449% accuracy; 89.424% F1-score (Table 4; averaging convention not specified) | 79.04% accuracy; 63.35% macro F1 on the L-HSAB test split |

The project's Bi-LSTM used the best validation checkpoint (best epoch 9; validation accuracy 79.89%) and stopped after 14 epochs under early stopping. Its test score should not be interpreted as a like-for-like replication of the paper's score because the dataset and language differ, and the paper's metric averaging convention is not clearly given.

## Part 5: Test Results

### 5.1 Final model comparison

The table combines the Bi-LSTM values in the original paper's Table 4 with the two project models evaluated on the same 1,150-record L-HSAB test split. Project precision and recall are **macro-averaged**; the paper reports a single precision, recall, and F1 value but does not state their averaging convention. Macro and weighted F1 are therefore unavailable for the paper and are not inferred.

| Model | Test set | Accuracy | Precision | Recall | F1-score | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Bi-LSTM (original paper) | Davidson, English | 0.8945 | 0.8925* | 0.8961* | 0.8942* | Not reported | Not reported |
| Bi-LSTM (ours) | L-HSAB, Levantine Arabic | 0.7904 | 0.6811 (macro) | 0.6115 (macro) | 0.6335 (macro) | 0.6335 | 0.7772 |
| LSTM baseline (ours) | L-HSAB, Levantine Arabic | 0.7696 | 0.6639 (macro) | 0.5926 (macro) | 0.6000 (macro) | 0.6000 | 0.7583 |

*Paper Table 4 reports these values, but does not identify their averaging convention; they must not be read as macro or weighted metrics. The paper's separate XGBoost result is not included in this three-model comparison because it is a binary experiment.

**Result sources:** paper values are from Mohbey et al. (2025), Table 4. Project Bi-LSTM accuracy, macro precision/recall/F1, and loss are in `results/bilstm_test_metrics.csv`; weighted F1 is in `results/final_results.csv`. Baseline metrics are in `results/final_results.csv`. Both project models use the same test split and label order. Per-class scores are in `results/per_class_metrics.csv`.

**Note on the baseline run.** The baseline's first run used post-padding and predicted *normal* for every tweet. This was a bug in the input format, not a tuning choice: the baseline was re-run with pre-padding (Part 3), with no change to its layers or hyperparameters, and the results above are from that run.

### 5.2 Training and validation curves

The plots below are the existing project figures from `results/bilstm_history.csv` and `results/baseline_history.csv`. They show training and validation accuracy and loss by epoch.

![Bi-LSTM training and validation accuracy and loss](../results/figures/bilstm_curves.png)

*Figure 1. Bi-LSTM learning curves. Validation accuracy is highest at epoch 9 (0.7989); training stopped after epoch 14 under early stopping. The callback monitored validation accuracy and restored the best weights.*

![LSTM baseline training and validation accuracy and loss](../results/figures/baseline_curves.png)

*Figure 2. LSTM baseline learning curves, plotted from the saved baseline history. Its recorded validation accuracy peaks at 0.7554 (epochs 6 and 7), while training accuracy continues to rise.*

### 5.3 Confusion matrices

Rows are true labels and columns are predicted labels, in the order **normal, abusive, hate**. The Bi-LSTM matrix is saved in `results/bilstm_confusion_matrix.csv`. The baseline matrix is counted from `results/baseline_test_predictions.csv` and matches the existing baseline confusion-matrix figure.

| Model | True \ Predicted | Normal | Abusive | Hate |
|---|---|---:|---:|---:|
| Bi-LSTM | Normal | 663 | 39 | 13 |
| Bi-LSTM | Abusive | 107 | 222 | 13 |
| Bi-LSTM | Hate | 26 | 43 | 24 |
| LSTM baseline | Normal | 613 | 97 | 5 |
| LSTM baseline | Abusive | 75 | 256 | 11 |
| LSTM baseline | Hate | 25 | 52 | 16 |

![Bi-LSTM confusion matrix](../results/figures/bilstm_confusion.png)

*Figure 3. Bi-LSTM confusion matrix on the 1,150-record test split.*

![LSTM baseline confusion matrix](../results/figures/baseline_confusion.png)

*Figure 4. LSTM baseline confusion matrix on the same test split.*

Both models correctly classify most normal tweets. The Bi-LSTM correctly identifies 24 of 93 hate tweets (recall 0.2581), while the baseline identifies 16 of 93 (recall 0.1720). Hate tweets are often assigned the abusive label (43 Bi-LSTM cases; 52 baseline cases). The models therefore remain substantially weaker on the minority hate class than on normal tweets.

## Part 6: Discussion

### 6.1 Measured findings

**Language and dataset size.** The original study reports results on 24,802 English Davidson tweets; this project uses Levantine Arabic L-HSAB, which contains 5,846 source tweets. After the project's duplicate and conflicting-label handling, 5,750 tweets remain for the stratified train/validation/test splits. Differences in language, collection, annotation, and dataset size mean these results are not a controlled cross-paper comparison.

**Class imbalance.** Hate is the smallest L-HSAB class: 468 of 5,846 source tweets (8.0%). The saved test split contains 93 hate tweets out of 1,150. On that test split, Bi-LSTM hate recall is 0.2581 (24/93) and baseline hate recall is 0.1720 (16/93), consistent with the confusion matrices above. The limited number of hate examples also means the per-class estimate is based on a much smaller test sample than normal or abusive performance.

**AraVec coverage.** The project measured AraVec vectors for **12,797 of 14,010** unique training-vocabulary words, a coverage of **91.3%** (not counting padding and unknown-token entries). The remaining 1,213 words (8.7%) have no matching AraVec vector and receive zero-valued embedding rows. Since the embedding is frozen, these missing words do not acquire trained embedding vectors during model fitting; this may limit representation of some dialect-specific or rare terms.

**Label definitions are not interchangeable.** L-HSAB's abusive class covers offensive, aggressive, insulting, or profane content. L-HSAB hate additionally requires abuse directed at a person or group based on a descriptive identity. Davidson et al.'s offensive category is not defined identically. Thus, the three labels in the two datasets cannot be assumed to have a one-to-one semantic mapping.

**Padding in 512-token inputs.** The EDA measurement on preprocessed L-HSAB tweets reports a mean of 9.45 whitespace tokens, median 9, 99th percentile 26, maximum 44, and zero examples exceeding 512 tokens. With fixed-length 512-token inputs, this leaves at least 468 padding positions even for the longest observed tweet; the mean tweet has about 503 padding positions. The large difference between typical tweet length and configured sequence length explains why most input positions are padding.

**XGBoost result in the original paper.** Mohbey et al. report XGBoost accuracy of 0.9465. This is a result from their conventional-classifier **binary** experiment, not the three-class Bi-LSTM evaluation. It should not be directly compared with either of our three-class test scores.

**Bi-LSTM versus the project's LSTM baseline.** On the shared L-HSAB test split, Bi-LSTM has accuracy 0.7904 versus 0.7696 (+2.09 percentage points), macro F1 0.6335 versus 0.6000 (+3.35 points), and weighted F1 0.7772 versus 0.7583 (+1.88 points). The Bi-LSTM improves per-class F1 for normal (0.8776 vs. 0.8585) and hate (0.3357 vs. 0.2560); abusive-class F1 is similar (0.6873 vs. 0.6854). The baseline has higher abusive recall (0.7485 vs. 0.6491), while Bi-LSTM has higher hate recall (0.2581 vs. 0.1720). These are measured results for the saved runs, not evidence of statistical significance.

### 6.2 Possible explanations and limitations

**Possible explanations.** English and Levantine Arabic differ in script, morphology, dialectal vocabulary, and the surface forms used in social-media posts. Together with the smaller L-HSAB sample and its distinct annotation rules, this makes direct transfer of the paper's performance unlikely. The imbalance means training sees fewer hate examples, and the confusion matrices show many hate examples classified as abusive. Uncovered AraVec words and the extensive padding in fixed-length inputs may also affect the representations. These are plausible contributing factors; this project did not run ablation experiments to isolate their effects.

The learning curves show increasing training accuracy alongside flatter or declining validation performance, particularly for the baseline, which is consistent with overfitting during these runs. This observation does not establish a single cause. Only one seed/run is reported for the final models, so the small Bi-LSTM advantage over the baseline should be interpreted as a result of these runs, not proof that Bi-LSTM will always perform better.

**Conclusion.** On this L-HSAB test split, the Bi-LSTM outperforms the single-layer LSTM baseline on accuracy, macro F1, weighted F1, and hate-class recall, though hate recall remains low for both. This experiment provides evidence for the Bi-LSTM's relative performance on this particular Arabic dataset and split. It does not establish direct comparability with the English Davidson results or the paper's binary XGBoost result.

## Part 7: Team Contributions

| Member | Work |
|---|---|
| Ali Ehab | Repository, folder layout and shared `config.py`; loading the raw L-HSAB file, removing duplicate and conflicting tweets, and the stratified 64/16/20 split (`01_data_prep`); the Arabic cleaning function (`src/data.py`); the tokenizer, AraVec embedding matrix and coverage (`src/embeddings.py`); the evaluation code (`src/evaluate.py`) and the final results notebook (`04_results`); re-running the baseline with pre-padding; merging all branches; the README. |
| Marwan Mohamed | Reading the paper's §3–§4, Table 1 and Algorithm 1 (`report/bilstm_m1_notes.md`); building the paper's Bi-LSTM and checking its parameter counts against Table 1; the smoke run, the training run with AraVec, and the single test evaluation (`02_bilstm`). |
| Mohamed Hamdy | The LSTM baseline (`03_baseline`); the dataset statistics and figures (`00_eda`); report Parts 1–6; the slides. |
| Abdullah Hesham | Fresh-clone reproducibility check: installed the requirements under Python 3.12, downloaded the NLTK stop words, fixed the README setup steps and the `04_results` notebook metadata that blocked execution, and ran `00_eda`, `01_data_prep` and `04_results` end to end. Built `05_demo`, which loads `results/bilstm_best.keras` and the saved 14,012-entry vocabulary and classifies five test examples plus six new dialect tweets. Re-checked the README results table, report Part 5 and slides 1, 6 and 9 against `results/final_results.csv`, `results/per_class_metrics.csv` and `results/bilstm_run_info.json`; all numbers matched. |
