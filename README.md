# Bi-LSTM Hate Speech Detection on Arabic Tweets (L-HSAB)

We re-implement the Bi-LSTM from **Mohbey et al. (2025)**, *Hate Speech Identification and Categorization on Social Media Using Bi-LSTM* ([DOI](https://doi.org/10.1633/JISTaP.2025.13.1.4)), and train it on **L-HSAB**, a dataset of Levantine Arabic tweets, instead of the paper's English tweets. We compare it with the paper's results and with a one-layer LSTM baseline.

## Results (test set, 1,150 tweets)

| Model | Dataset | Accuracy | Macro F1 |
|---|---|---:|---:|
| Bi-LSTM (paper, Table 4) | Davidson (English) | 0.8945 | 0.8942* |
| **Bi-LSTM (ours)** | L-HSAB (Arabic) | **0.7904** | **0.6335** |
| LSTM baseline (ours) | L-HSAB (Arabic) | 0.7696 | 0.6000 |

\* The paper does not say how its F1 is averaged.

The full results, figures and discussion are in [`report/report.pdf`](report/report.pdf) and [`notebooks/04_results.ipynb`](notebooks/04_results.ipynb).

## Data

- **Dataset:** L-HSAB, 5,846 tweets labeled *normal*, *abusive* or *hate* ([GitHub](https://github.com/Hala-Mulki/L-HSAB-First-Arabic-Levantine-HateSpeech-Dataset)). The original file is in `data/raw/L-HSAB.tsv`, and the train/validation/test splits (64/16/20, stratified, seed 42) are in `data/splits/`.
- **Embeddings:** AraVec 3.0, Twitter, unigram CBOW, 100-d ([AraVec](https://github.com/bakrianoo/aravec)). The finished embedding matrix is already in `data/processed/`, so you **don't need AraVec** to run the models. You only need it to rebuild the matrix: put `full_uni_cbow_100_twitter.mdl` (and its `.npy` files) in `data/embeddings/`.

## How to run

Use Python 3.12 (the committed model was saved with TensorFlow 2.22 and Keras 3.16) and a virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -c "import nltk; nltk.download('stopwords')"
```

Start Jupyter **from inside `notebooks/`**: every notebook resolves the project root as the parent of its working directory, so running it from the repository root breaks the imports.

```bash
cd notebooks
jupyter lab        # or: jupyter notebook
```

Then run the notebooks in order:

| Notebook | What it does |
|---|---|
| `00_eda.ipynb` | Dataset statistics and plots |
| `01_data_prep.ipynb` | Removes duplicates, makes the splits, cleans the text, checks the embedding matrix |
| `02_bilstm.ipynb` | The paper's Bi-LSTM: build, train, test (saves `results/bilstm_best.keras`) |
| `03_baseline.ipynb` | The one-layer LSTM baseline |
| `04_results.ipynb` | Final table, confusion matrices and training curves |
| `05_demo.ipynb` | Classifies example tweets, or your own, with the trained Bi-LSTM |

`02_bilstm` and `03_baseline` retrain from scratch and overwrite the saved model and results; only run them if you intend to replace those files. `05_demo` just needs the committed `results/bilstm_best.keras`.

Every setting (seed, max length, batch size, learning rate, epochs, dropout…) is in `config.py`.

## Repository layout

```
config.py        shared settings
src/             cleaning (data.py), embeddings, evaluation, seed
notebooks/       00–05 above
data/            raw file, splits, embedding matrix + vocabulary
results/         histories, predictions, metrics, figures
report/          the report
slides/          the presentation (open slides/index.html in a browser)
paper/           the original paper
```

## Team

Ali Ehab · Marwan Mohamed · Mohamed Hamdy · Abdullah Hesham
