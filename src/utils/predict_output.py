import pandas as pd
import os


def predict_output(best_model: dict, test_df: pd.DataFrame, identifiers: pd.Series, path: str="submission.csv") -> None:
    """Takes the best model and predicts Churn on a test set with no classifications.
    Outputs a two column CSV file that contains the 'Customer ID' and 'Churn' probability.

    Args:
        best_model (dict): dictionary of best model. Must include "model" as an entry with the sklearn model.
        test_df (pd.DataFrame): cleaned DataFrame with the unclassified testing data
        identifiers (pd.Series): Series with data identifiers in the same order as `test_df`
        path (str): path to save the CSV file to.
    """
    # only take the second column which contains probability for 1 (Churn)
    real_test_prob = best_model['model'].predict_proba(test_df)[:, 1]

    # create a DataFrame from the identifier Series
    output = pd.DataFrame(identifiers)
    output["Churn"] = real_test_prob
    os.makedirs("output", exist_ok=True)
    output.to_csv(path, index=False)
    

if __name__ == "__main__":
    from src.data.load_data import load_dataset
    from src.data.preprocess import clean_dataset
    from src.features.build_features import build_features
    from src.data.split_data import split_dataset
    from src.models.dt_model import train_dt_model

    raw = load_dataset("data/raw/churn_train.csv")
    raw_test = load_dataset("data/raw/churn_test.csv")
    clean = clean_dataset(raw)
    clean_test = clean_dataset(raw_test)
    features = build_features(clean)
    features_test = build_features(clean_test)
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(features)

    dt_model = {"train": train_dt_model}
    dt_model["model"], dt_model["label"] = dt_model["train"](X_train, y_train)
    
    predict_output(dt_model, features_test, raw_test['CustomerID'], "output/do_not_use_me.csv")