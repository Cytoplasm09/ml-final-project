# Customer Churn Prediction

MAT311 final project. The goal is to predict whether a subscription customer will churn (cancel) from their usage, support and billing history.

The project compares three models:

- **Baseline:** always predicts "no churn". It sets the minimum score any real model has to beat.
- **k-nearest neighbors (k-NN):** k is chosen by cross-validation.
- **Decision tree:** the maximum depth and minimum split size are chosen by cross-validation.

The model with the higher validation ROC AUC (k-NN or decision tree) is checked on a held-out test split, then used to predict churn probabilities for the unlabeled competition test set.

## Data

The data lives in `data/raw/`:

- `churn_train.csv`: about 303,000 customers with a `Churn` label (1 = churned, 0 = stayed). About 30% of customers churned.
- `churn_test.csv`: about 134,000 customers without labels. The pipeline predicts churn for these.

Each row has `CustomerID`, `Age`, `Gender`, `Tenure`, `Usage Frequency`, `Support Calls`, `Payment Delay`, `Subscription Type`, `Contract Length`, `Total Spend`, `Last Interaction`, `Customer Status`, `Last Due Date` and `Last Payment Date`.

### Cleaning decisions

- **`Payment Delay`** is recomputed as `Last Payment Date − Last Due Date` (in days). This matches the original value in every row where it exists, and it fills in the missing values. In the raw training data, the missing values occurred almost only for churned customers, so they would have leaked the label.
- **`Customer Status`** is dropped. In the training data it lines up exactly with `Churn` (every inactive customer churned), so it leaks the label. Every customer in the test file is active.
- **`CustomerID`** is dropped because it is only an identifier.
- **`Support Calls`** uses the text `none` for zero. It is converted to a number.
- **Categories** are encoded as numbers: `Subscription Type` (Basic/Standard/Premium → 0/1/2), `Contract Length` (Monthly/Quarterly/Annual → 0/1/2) and `Gender` (Male/Female → 0/1).
- **Other missing values** (`Tenure`, `Support Calls`, `Last Interaction`) are filled with the training median inside the k-NN pipeline, so the medians are only learned from training data. The decision tree handles missing values directly.

## Pipeline

`main.py` runs every step from start to finish and prints which step is running and how long it took:

1. Load and clean the training data.
2. Build model features (encode categories).
3. Plot exploratory charts.
4. Split the data into 60% training, 20% validation and 20% test sets, stratified on `Churn`.
5. Train the baseline, k-NN and decision tree models. k-NN and the tree are tuned with 3-fold cross-validation on ROC AUC.
6. Compare all three models on the same validation set: confusion matrices, a bar chart of accuracy, precision, recall and F1, and the ROC AUC of each.
7. Pick the better of k-NN and the decision tree by validation AUC, then check it on the held-out test split.
8. Plot the ROC curves of all three models on one graph, and the best model's confusion matrix on the test split.
9. Predict churn probabilities for `data/raw/churn_test.csv` and save them to `output/submission.csv`.

All random steps use the seed `123`, so results are reproducible.

## Project layout

```
.
├── main.py                  # Runs the whole pipeline
├── requirements.txt         # Package versions used
├── data/
│   ├── external/            # (unused)
│   ├── processed/           # Cleaned data and splits, written when the src/data modules are run on their own
│   └── raw/
│       ├── churn_train.csv
│       └── churn_test.csv
├── notebooks/
│   └── customer_churn_analysis.ipynb   # Exploration and prototyping
├── output/
│   └── submission.csv       # Created by main.py (not tracked by git)
└── src/
    ├── data/
    │   ├── load_data.py     # Reads a CSV file
    │   ├── preprocess.py    # Cleaning: Payment Delay, Support Calls, dropping leaking columns
    │   └── split_data.py    # Train/validation/test split
    ├── features/
    │   └── build_features.py   # Encodes the categorical columns
    ├── models/
    │   ├── dumb_model.py    # Baseline that always predicts "no churn"
    │   ├── knn_model.py     # k-NN pipeline (impute, scale, k-NN) and grid search over k
    │   ├── dt_model.py      # Decision tree and grid search over depth and split size
    │   └── train_model.py   # Plots several ROC curves on one graph
    ├── utils/
    │   └── helper_functions.py  # Console output and step timing
    └── visualization/
        ├── eda.py           # Exploratory plots
        └── performance.py   # Confusion matrices and metric comparison chart
```

The notebook is only for exploration. `main.py` is the entry point that reproduces the results.

## Running it

Set up the environment (Python 3.13):

```bash
conda create -n ml-final python=3.13
conda activate ml-final
pip install -r requirements.txt
```

Run the pipeline from the project root:

```bash
python main.py
```

Plots open one at a time. Close each window to continue. Grid search for k-NN takes the longest step; it runs on all CPU cores. The predictions are saved to `output/submission.csv` with one row per customer (`CustomerID`, `Churn` probability).

Each module in `src/` can also be run on its own from the project root, for example `python -m src.visualization.eda`.

## Dependencies

Listed with exact versions in `requirements.txt`:

- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn

---

## Use of AI

Claude (Anthropic) was used to help with:

- **Documentation:** writing this README and adding explanatory comments to the code.
- **Console output:** the helper functions in `src/utils/helper_functions.py` (`print_header`, `print_info`, `start_step`, `end_step`), which print each pipeline step with timing and line up the printed values so the output is easy to read.
