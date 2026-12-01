"""Utility helpers for model training and evaluation."""

from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt


def plot_roc_curves(models: list[dict], y_true, title: str = "ROC Curves") -> None:
    """Plot one ROC curve per model on the same graph.

    `y_true` holds the true 0/1 labels, shared by every model. Each entry in `models` is a dict with:
        label  - name shown in the legend, e.g. "DT (depth=9)"
        y_prob - the predicted probability of class 1 for the rows in y_true
        color  - optional line color, so each model keeps the same color across plots
        style  - optional line style, e.g. "--"

    The AUC of each curve is added to its legend entry.
    """

    plt.figure(figsize=(7, 6))
    for model in models:
        fpr, tpr, _ = roc_curve(y_true, model["y_prob"])
        auc = roc_auc_score(y_true, model["y_prob"])
        plt.plot(
            fpr,
            tpr,
            linestyle=model.get("style", "-"),
            color=model.get("color"),
            linewidth=2,
            label=f"{model['label']}  (AUC = {auc:.3f})",
        )
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    from src.data.load_data import load_dataset
    from src.data.preprocess import clean_dataset
    from src.features.build_features import build_features
    from src.data.split_data import split_dataset
    from src.models.dt_model import train_dt_model

    raw = load_dataset("data/raw/churn_train.csv")
    clean = clean_dataset(raw)
    features = build_features(clean)
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(features)
    dt_model, dt_label = train_dt_model(X_train, y_train)
    plot_roc_curves([
        {"label": dt_label, "y_prob": dt_model.predict_proba(X_val)[:, 1]},
    ], y_val)
