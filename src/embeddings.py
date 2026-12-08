import numpy as np, keras, pathlib
from gensim.models import Word2Vec
import config
from src.data import load_split, clean_text

path = pathlib.Path(__file__).parent.parent / "data" / "processed"
AraVecFile = "full_uni_cbow_100_twitter.mdl"

def build():
    path.mkdir(exist_ok=True)
    texts = load_split("train")["text"].apply(clean_text).tolist()
    tokenizer = keras.layers.TextVectorization(max_tokens=config.VOCAB_SIZE, output_sequence_length=config.MAX_LEN, standardize=None, split="whitespace")
    tokenizer.adapt(texts)
    vocabulary = tokenizer.get_vocabulary()
    wv = Word2Vec.load(str(path.parent / "embeddings" / AraVecFile )).wv
    matrix = np.array([wv[word] if word in wv else np.zeros(config.EMBED_DIM) for word in vocabulary])
    coverage = len([w for w in vocabulary[2:] if w in wv]) / len(vocabulary[2:])
    (path / "vocab.txt").write_text("\n".join(vocabulary[2:]), encoding="utf-8")
    np.save(path / "embedding_matrix.npy", matrix)
    return len(vocabulary), matrix.shape, coverage

def load_vectorizer():
    words = (path / "vocab.txt").read_text(encoding="utf-8").split("\n")
    return keras.layers.TextVectorization(vocabulary=words, output_sequence_length=config.MAX_LEN, standardize=None, split="whitespace")

def load_embedding_matrix():
    return np.load(path / "embedding_matrix.npy")
