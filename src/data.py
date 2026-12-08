import re
from nltk.corpus import stopwords
import pandas as pd, pathlib  
import unicodedata
data_dir = pathlib.Path(__file__).parent.parent / "data" / "splits"

def load_split(name):
    file = data_dir / f"{name}.csv"
    return pd.read_csv(file)

DELETE_CHARS = (
    "\u0610\u0611\u0612\u0613\u0614\u0615\u0616\u0617\u0618\u0619\u061a"  # Quranic marks
    "\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652\u0653\u0654\u0655"  # tashkeel
    "\u0656\u0657\u0658\u0659\u065a\u065b\u065c\u065d\u065e\u065f"  # rare extra tashkeel
    "\u0670"  # ألف خنجرية
    "\u0640"  # tatweel
)

ARABIC_TRANS = str.maketrans("ڤژچپگةىٱآإأ", "فزجبكهياااا", DELETE_CHARS)

def normalize_data(text):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"http\S+|www\S+|@\S+|\bRT\b", " ", text)  
    text = text.translate(ARABIC_TRANS)  
    text = re.sub(r"(.)\1+", r"\1\1", text).replace("يي" ,"ي").replace("اا" ,"ا").replace("وو" ,"و")

    text = re.sub(r"[^\u0621-\u064A]", " ", text)
    return text

STOPWORDS = {normalize_data(w).strip() for w in stopwords.words("arabic")}

def clean_text(text):
    text = normalize_data(text)
    words = text.split()
    words = [w for w in words if w not in STOPWORDS]
    text = " ".join(words)
    return text