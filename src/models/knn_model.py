import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV


def train_knn_model(X_train: pd.DataFrame, y_train: pd.Series) -> tuple[GridSearchCV, str]:
    """Train and return a k-NN classifier."""
    # imputing and scaling are inside the pipeline so they are only fit on the training folds (no leakage)
    # scaling matters because k-NN uses distances
    model = Pipeline([
        ("imputer", SimpleImputer(strategy='median')),
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier())
    ])
    # parameter names are the pipeline step name + "__" + the parameter name
    parameter = {"knn__n_neighbors": [5, 25, 101, 151, 201]}
    cv = GridSearchCV(model, param_grid=parameter, scoring='roc_auc', cv=3, n_jobs=-1)
    
    # only train on a random sample of 30,000 rows to speed up the model
    X_sub = X_train.sample(n=30000, random_state=123)
    y_sub = y_train.loc[X_sub.index]

    cv.fit(X_sub, y_sub)
    k = cv.best_params_['knn__n_neighbors']
    return cv, f"{k}-NN"