"""Plots comparing the decision tree, KNN and baseline (dumb) models."""

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score


def plot_confusion_matrices(y_test, y_pred_dt, y_pred_knn, y_pred_dumb,
                            dt_label: str = 'Decision Tree', knn_label: str = 'k-NN',
                            dumb_label: str = 'Always No Churn') -> None:
    """Plot confusion matrices for the decision tree, k-NN and baseline (dumb) models."""
    models = [
        (dt_label, y_pred_dt, 'Reds'),
        (knn_label, y_pred_knn, 'Blues'),
        (dumb_label, y_pred_dumb, 'Greys'),
    ]

    fig, axes = plt.subplots(1, len(models), figsize=(15, 4))
    for ax, (label, y_pred, cmap) in zip(axes, models):
        # labels=[0, 1] keeps a 2x2 matrix even when a model only ever predicts one class
        conf = confusion_matrix(y_test, y_pred, labels=[0, 1])
        sns.heatmap(conf, annot=True, fmt='d', cmap=cmap, ax=ax)
        ax.set_title(label)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
    plt.tight_layout()
    plt.show()


def _scores(y_test, y_pred) -> list:
    """Accuracy, precision, recall and F1 for one model's predictions."""
    return [
        accuracy_score(y_test, y_pred),
        precision_score(y_test, y_pred, zero_division=0),
        recall_score(y_test, y_pred, zero_division=0),
        f1_score(y_test, y_pred, zero_division=0),
    ]


def plot_performance_comparison(y_test, y_pred_dt, y_pred_knn, y_pred_dumb,
                                dt_label: str = 'Decision Tree', knn_label: str = 'k-NN',
                                dumb_label: str = 'Always No Churn') -> None:
    """Create a bar chart comparing the metrics of all three models."""
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    df = pd.DataFrame({
        'Metric': metrics,
        knn_label: _scores(y_test, y_pred_knn),
        dt_label: _scores(y_test, y_pred_dt),
        dumb_label: _scores(y_test, y_pred_dumb),
    })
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
    from src.models.knn_model import train_knn_model
    from src.models.dumb_model import train_dumb_model

    raw = load_dataset("data/raw/churn_train.csv")
    clean, _ = clean_dataset(raw, None)
    features = build_features(clean)
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(features)
    dt_model, depth = train_dt_model(X_train, y_train)
    knn_model, k = train_knn_model(X_train, y_train)
    y_pred_dt = dt_model.predict(X_val)
    y_pred_knn = knn_model.predict(X_val)
    y_pred_dumb = train_dumb_model(X_train, y_train).predict(X_val)
    dt_label, knn_label = f"DT (depth={depth})", f"k-NN (k={k})"
    plot_confusion_matrices(y_val, y_pred_dt, y_pred_knn, y_pred_dumb, dt_label, knn_label)
    plot_performance_comparison(y_val, y_pred_dt, y_pred_knn, y_pred_dumb, dt_label, knn_label)
