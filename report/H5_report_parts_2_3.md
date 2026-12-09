# H5 Report: Parts 2 and 3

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
