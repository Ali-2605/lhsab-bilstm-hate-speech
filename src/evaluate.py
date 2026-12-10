import pandas as pd
import pathlib
import matplotlib.pyplot as plt
import config
from sklearn.metrics import (accuracy_score, classification_report, precision_recall_fscore_support,
                             confusion_matrix, ConfusionMatrixDisplay)

results = pathlib.Path(__file__).parent.parent / "results"
figures = results / "figures"


def load_predictions(name):
    # Agreed format: id, true_label, pred_label with labels as words.
    # The bilstm file calls the column predicted_label and the baseline file stores
    # labels as 0/1/2 (order of config.LABELS), so both are brought to the agreed format here.
    df = pd.read_csv(results / f"{name}_test_predictions.csv")
    df = df.rename(columns={"predicted_label": "pred_label"})
    for col in ["true_label", "pred_label"]:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].map(lambda i: config.LABELS[int(i)])
    return df


def evaluate(name):
    df = load_predictions(name)
    true = df["true_label"]
    pred = df["pred_label"]
    print(classification_report(true, pred, labels=config.LABELS, digits=4, zero_division=0))

    cm = confusion_matrix(true, pred, labels=config.LABELS)
    ConfusionMatrixDisplay(cm, display_labels=config.LABELS).plot(cmap="Blues", colorbar=False)
    plt.title(name)
    plt.savefig(figures / f"{name}_confusion.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()

    precision, recall, f1, support = precision_recall_fscore_support(
        true, pred, labels=config.LABELS, zero_division=0)
    macro = precision_recall_fscore_support(true, pred, labels=config.LABELS, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(true, pred, labels=config.LABELS, average="weighted", zero_division=0)

    summary = {"model": name, "accuracy": accuracy_score(true, pred),
               "precision_macro": macro[0], "recall_macro": macro[1], "f1_macro": macro[2],
               "f1_weighted": weighted[2]}
    per_class = pd.DataFrame({"model": name, "class": config.LABELS, "precision": precision,
                              "recall": recall, "f1": f1, "support": support})
    return summary, per_class, cm


def plot_history(name):
    file = results / f"{name}_history.csv"
    df = pd.read_csv(file)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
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
    plt.savefig(figures / f"{name}_curves.png", dpi=150, bbox_inches="tight")
    plt.show()
    plt.close()
