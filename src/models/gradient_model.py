import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


def train_gradient_model(X_train: pd.DataFrame, y_train: pd.Series) -> tuple[HistGradientBoostingClassifier, str]:
    """Train Histogram Gradient Boosting Classifer tree."""
    

    model = HistGradientBoostingClassifier(random_state=123)
    model.fit(X_train, y_train)
    return model, "Hist Gradient Boost"