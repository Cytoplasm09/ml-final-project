import pandas as pd
from sklearn.dummy import DummyClassifier


def train_dumb_model(X_train: pd.DataFrame, y_train: pd.Series) -> tuple[DummyClassifier, str]:
    """Train a model that always predicts the majority class (no churn).
    
    Returns:
        Tuple with the model (`DummyClassifier`) and the label name (`str`).
    """
    # every row gets a churn probability of 0, so its ROC curve is the diagonal (AUC = 0.5)
    model = DummyClassifier(strategy="constant", constant=0)
    model.fit(X_train, y_train)
    return model, "Dumb"