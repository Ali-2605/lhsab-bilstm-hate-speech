import pandas as pd
import pathlib
import matplotlib.pyplot as plt
import config
from sklearn.metrics import accuracy_score, classification_report, f1_score, confusion_matrix, ConfusionMatrixDisplay

results = pathlib.Path(__file__).parent.parent / "results"
figures = results / "figures"

def evaluate(name):
    file = results / f"{name}_test_predictions.csv"
    df = pd.read_csv(file)
    true = df["true_label"]
    pred = df["pred_label"]
    accuracy = accuracy_score(true, pred)
    print(classification_report(true, pred, labels=config.LABELS, digits=4))
    cm = confusion_matrix(true, pred, labels=config.LABELS)
    ConfusionMatrixDisplay(cm, display_labels=config.LABELS).plot()
    plt.title(name)
    plt.savefig(figures / f"{name}_confusion.png")
    return {"accuracy": accuracy, "f1_macro": f1_score(true, pred, labels=config.LABELS, average="macro"), "f1_weighted": f1_score(true, pred, labels=config.LABELS, average="weighted")}

def plot_history(name):
    file = results / f"{name}_history.csv"
    df = pd.read_csv(file)
    fig, axes = plt.subplots(1, 2)
    axes[0].plot(df["epoch"], df["loss"], label="loss")
    axes[0].plot(df["epoch"], df["val_loss"], label="val_loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[1].plot(df["epoch"], df["accuracy"], label="accuracy")
    axes[1].plot(df["epoch"], df["val_accuracy"], label="val_accuracy")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    plt.suptitle(name)
    plt.savefig(figures / f"{name}_curves.png")
