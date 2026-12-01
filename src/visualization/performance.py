"""Plots comparing the trained models side by side."""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score


def plot_confusion_matrices(models, y_true) -> None:
    """Plot one confusion matrix per model, side by side.

    Each model dict needs 'label', 'y_pred' (predictions for the rows in y_true) and 'cmap'.
    """

    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 4))
    for ax, model in zip(axes, models):
        # labels=[0, 1] keeps a 2x2 matrix even when a model only ever predicts one class
        conf = confusion_matrix(y_true, model['y_pred'], labels=[0, 1])
        sns.heatmap(conf, annot=True, fmt='d', cmap=model['cmap'], ax=ax)
        ax.set_title(model['label'])
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
    plt.tight_layout()
    plt.show()


def _scores(y_true, y_pred) -> list:
    """Accuracy, precision, recall and F1 for one model's predictions."""
    return [
        accuracy_score(y_true, y_pred),
        precision_score(y_true, y_pred, zero_division=0),
        recall_score(y_true, y_pred, zero_division=0),
        f1_score(y_true, y_pred, zero_division=0),
    ]


def plot_performance_comparison(models, y_true) -> None:
    """Create a bar chart comparing the metrics of all the models.

    Each model dict needs 'label' and 'y_pred' (predictions for the rows in y_true).
    """
    data = {'Metric': ['Accuracy', 'Precision', 'Recall', 'F1 Score']}

    for model in models:
        data[model['label']] = _scores(y_true, model['y_pred'])
    df = pd.DataFrame(data)

    df.plot(x='Metric', kind='bar', figsize=(9, 5))
    plt.ylim(0, 1)
    plt.title('Model Performance Comparison')
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    from src.data.load_data import load_dataset
    from src.data.preprocess import clean_dataset
    from src.features.build_features import build_features
    from src.data.split_data import split_dataset
    from src.models.dt_model import train_dt_model
    from src.models.dumb_model import train_dumb_model

    raw = load_dataset("data/raw/churn_train.csv")
    clean = clean_dataset(raw)
    features = build_features(clean)
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(features)

    models = [
        {"train": train_dumb_model, "cmap": "Greys"},
        {"train": train_dt_model, "cmap": "Blues"},
    ]
    for model in models:
        model["model"], model["label"] = model["train"](X_train, y_train)
        model["y_pred"] = model["model"].predict(X_val)

    plot_confusion_matrices(models, y_val)
    plot_performance_comparison(models, y_val)
