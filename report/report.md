## Report: Parts 1–4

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

The original dataset contains 5,846 records. Before splitting, Ali's data-preparation notebook removes tweets with conflicting labels and keeps only one copy of otherwise duplicated tweets, leaving **5,750** records for modeling. The stratified split saved by the project contains:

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
| Bi-LSTM layers | Two stacked layers: 32 units per direction, then 16 units per direction | Same: 32 units per direction, then 16 units per direction |
| Dense layers and activations | Two 16-unit dense layers; hidden activations not specified. Three-unit Softmax output | Two 16-unit ReLU layers; three-unit Softmax output |
| Dropout | Five Dropout layers; rate not reported | Five Dropout layers, each with rate 0.2 |
| Optimizer and learning rate | Adam, 0.001 | Adam, 0.001 |
| Batch size and epochs | Batch size 64; maximum 100 epochs | Batch size 64; maximum 100 epochs |
| Early stopping | Monitor validation accuracy; patience 5. Best-weight restoration is not specified in the paper | Monitor `val_accuracy`; patience 5; restore best weights and save the best-validation checkpoint |
| Data split proportions | Described as 80% training / 20% test, with validation set to 20% of the training portion; implied effective proportions 64% / 16% / 20% | 3,680 train / 920 validation / 1,150 test from 5,750 records: 64% / 16% / 20%, stratified |
| Reported Bi-LSTM test result | 89.449% accuracy; 89.424% F1-score (Table 4; averaging convention not specified) | 79.04% accuracy; 63.35% macro F1 on the L-HSAB test split |

The project's Bi-LSTM used the best validation checkpoint (best epoch 9; validation accuracy 79.89%) and stopped after 14 epochs under early stopping. Its test score should not be interpreted as a like-for-like replication of the paper's score because the dataset and language differ, and the paper's metric averaging convention is not clearly given.
