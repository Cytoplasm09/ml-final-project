from src.data.load_data import load_dataset
from src.data.preprocess import clean_dataset
from src.visualization.eda import plot_eda
from src.data.split_data import split_dataset
from src.features.build_features import build_features
from src.models.train_model import plot_roc_curves
from src.models.dumb_model import train_dumb_model
from src.models.knn_model import train_knn_model
from src.models.dt_model import train_dt_model
from src.models.gradient_model import train_gradient_model
from src.visualization.performance import (
    plot_confusion_matrices,
    plot_performance_comparison,
)
from src.utils.helper_functions import print_header, print_info, start_step, end_step
from sklearn.metrics import confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
import os

TRAIN_PATH = "data/raw/churn_train.csv"
TEST_PATH = "data/raw/churn_test.csv"
SUBMISSION_PATH = "output/submission.csv"

models = [
    {"name": "dumb",        "train": train_dumb_model,      "color": "#2a6fdb",  "cmap": "Greys"},
    #{"name": "knn",         "train": train_knn_model,       "color": "#e07b1a",  "cmap": "Oranges"},
    {"name": "dt",          "train": train_dt_model,        "color": "#dbd529",  "cmap": "Blues"},
    {"name": "gradient",    "train": train_gradient_model,  "color": "#c70afc",  "cmap": "Purples"},
]


def main() -> None:
    # random seed is set for each function call using random_state=123
    
    print_header("Customer Churn Prediction")

    t = start_step("Loading data")
    raw_df = load_dataset(TRAIN_PATH)
    end_step(t)
    print_info("Raw dataset shape", raw_df.shape)

    t = start_step("Cleaning data")
    clean_df = clean_dataset(raw_df)
    end_step(t)
    print_info("Cleaned dataset shape", clean_df.shape)

    t = start_step("Building features")
    clean_df = build_features(clean_df)
    end_step(t)

    # Plotting steps are not timed because plt.show() waits until the window is closed to continue
    start_step("Creating EDA visuals")
    plot_eda(clean_df)

    t = start_step("Splitting data")
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(clean_df)
    end_step(t)
    print_info("Training rows", len(X_train))
    print_info("Validation rows", len(X_val))
    print_info("Test rows", len(X_test))
    
    # Model training
    for model in models:
        t = start_step(f"Training {model['name']} Model")
        model["model"], model["label"] = model["train"](X_train, y_train)
        end_step(t)
    
    # Evaluating models
    for model in models:
        t = start_step(f"Evaluating {model['label']} on validation set")
        model['y_pred'] = model['model'].predict(X_val)
        # [:, 1] keeps only the probability of churn, which the ROC curve needs
        model['y_prob'] = model['model'].predict_proba(X_val)[:, 1]
        end_step(t)

    start_step("Plotting validation results")
    plot_confusion_matrices(models, y_val)
    plot_performance_comparison(models, y_val)

    # score each model using ROC AUC
    for model in models:
        model['auc'] = roc_auc_score(y_val, model['y_prob'])
        print_info(f"{model['label']} validation AUC", f"{model['auc']:.3f}")

    # Pick the model with the highest validation AUC
    best_model = models[0]
    for model in models:
        if model['auc'] > best_model['auc']:
            best_model = model
    print_info("Best model", best_model['label'])

    # Check the best model on the held-out test split
    t = start_step(f"Testing best model ({best_model['label']})")
    y_test_pred = best_model['model'].predict(X_test)
    test_prob = best_model['model'].predict_proba(X_test)[:, 1]
    print_info(f"{best_model['label']} test AUC", f"{roc_auc_score(y_test, test_prob):.3f}")
    end_step(t)

    start_step("Plotting ROC curves and test confusion matrix")
    plot_roc_curves(models, y_val, title="ROC Curves (validation)")

    # Confusion matrix for best model
    cm = confusion_matrix(y_test, y_test_pred)
    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Best Model ({best_model['label']}) Confusion Matrix - Test Set")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

    t = start_step(f"Predicting churn for test file using ({best_model['label']})")
    raw_test_df = load_dataset(TEST_PATH)
    # the unlabeled test file goes through the same cleaning and feature steps so its columns match the training data
    clean_test_df = clean_dataset(raw_test_df)
    clean_test_df = build_features(clean_test_df)
    real_test_prob = best_model['model'].predict_proba(clean_test_df)[:, 1]

    # take the IDs from raw_test_df because clean_dataset drops CustomerID, the rows are still in the same order
    output = raw_test_df[["CustomerID"]].copy()
    output["Churn"] = real_test_prob
    os.makedirs("output", exist_ok=True)
    output.to_csv(SUBMISSION_PATH, index=False)
    end_step(t)
    print_info("Predictions saved to", SUBMISSION_PATH)

    print()
    print_header("Done")


if __name__ == "__main__":
    main()
