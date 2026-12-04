import pandas as pd


def load_dataset(file_path: str) -> pd.DataFrame:
    """Load the dataset.
    
    Returns:
        Tuple with the model (`GridSearchCV`) and the label name (`str`).
    """
    return pd.read_csv(file_path)


if __name__ == "__main__":
    df = load_dataset("data/raw/churn_train.csv")
    print(df.head())
