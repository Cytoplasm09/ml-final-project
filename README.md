# Customer Churn Prediction

MAT311 final project. The goal is to predict whether a subscription customer will churn (cancel) from their usage, support and billing history.

`main.py` trains several models, compares them on a validation set, picks the one with the highest ROC AUC, checks it on a held-out test split, and uses it to predict churn probabilities for the unlabeled competition test set.

## Models

| Model                       | File                           | Notes                                                                                                                                                                    |
| --------------------------- | ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Baseline ("Dumb")           | `src/models/dumb_model.py`     | Always predicts "no churn". Sets the minimum score any real model has to beat (accuracy ≈ 0.70, AUC = 0.5).                                                              |
| k-nearest neighbors         | `src/models/knn_model.py`      | Pipeline of median imputing, scaling and k-NN. k is chosen by 3-fold cross-validation on ROC AUC, using a random sample of 30,000 training rows to keep the search fast. |
| Decision tree               | `src/models/dt_model.py`       | `max_depth` (2–19) and `min_samples_leaf` (1–9) are chosen by 3-fold cross-validation on ROC AUC.                                                                        |
| Histogram gradient boosting | `src/models/gradient_model.py` | scikit-learn's `HistGradientBoostingClassifier` with default settings.                                                                                                   |

The models that run are listed in the `models` list at the top of `main.py`. Each entry gives the model's training function, plus the colors used in its plots. Every training function returns the fitted model and a label for the plots (for example `DT (depth=8)` or `101-NN`). To leave a model out of a run, comment out its line. To add one, write a training function with the same return values and add a line to the list.

## Data

The data lives in `data/raw/`:

- `churn_train.csv`: about 303,000 customers with a `Churn` label (1 = churned, 0 = stayed). About 30% of customers churned.
- `churn_test.csv`: about 134,000 customers without labels. The pipeline predicts churn for these.

Each row has `CustomerID`, `Age`, `Gender`, `Tenure`, `Usage Frequency`, `Support Calls`, `Payment Delay`, `Subscription Type`, `Contract Length`, `Total Spend`, `Last Interaction`, `Customer Status`, `Last Due Date` and `Last Payment Date`.

### Cleaning decisions

- **`Payment Delay`** is recomputed as `Last Payment Date − Last Due Date` (in days). This matches the original value in every row where it exists, and it fills in the missing values. In the raw training data, the missing values occurred almost only for churned customers, so they would have leaked the label.
- **`Customer Status`** is dropped. In the training data it lines up exactly with `Churn` (every inactive customer churned), so it leaks the label. Every customer in the test file is active.
- **`CustomerID`** is dropped because it is only an identifier. It is kept aside to label the predictions.
- **`Support Calls`** uses the text `none` for zero. It is converted to a number.
- **`Tenure`** missing values are filled with 0.
- **Categories** are encoded as numbers: `Subscription Type` (Basic/Standard/Premium → 0/1/2), `Contract Length` (Monthly/Quarterly/Annual → 0/1/2) and `Gender` (Male/Female → 0/1).
- **Other missing values** (`Support Calls`, `Last Interaction`) are left in the data. The decision tree and gradient boosting handle missing values directly. The k-NN pipeline fills them with the median of its training rows, so nothing is learned from validation or test data.

The training and test files go through the same cleaning and feature steps, so their columns match.

## Pipeline

`main.py` runs every step from start to finish and prints which step is running and how long it took:

1. Load the training and test files.
2. Clean both files.
3. Build model features (encode categories).
4. Plot exploratory charts.
5. Split the training data into 60% training, 20% validation and 20% test sets, stratified on `Churn`.
6. Train every model in the `models` list on the training set.
7. Evaluate every model on the same validation set:
   - one confusion matrix per model, side by side
   - a bar chart of accuracy, precision, recall and F1
   - the ROC AUC of each model, printed to the console
8. Pick the model with the highest validation AUC and check it on the held-out test split.
9. Plot the ROC curves of all models on one graph, and the best model's confusion matrix on the test split.
10. Predict churn probabilities for `data/raw/churn_test.csv` with the best model and save them to `output/submission.csv`.

Every random step uses `random_state=123`, so results are reproducible.

## Project layout

```
.
├── main.py                  # Runs the whole pipeline
├── requirements.txt         # Package versions used
├── data/
│   ├── external/            # (unused)
│   ├── processed/           # Cleaned data and splits, written when the src/data modules are run on their own (not tracked by git)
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
    │   ├── preprocess.py    # Cleaning: Payment Delay, Support Calls, Tenure, dropping leaking columns
    │   └── split_data.py    # Train/validation/test split
    ├── features/
    │   └── build_features.py    # Encodes the categorical columns
    ├── models/
    │   ├── dumb_model.py        # Baseline that always predicts "no churn"
    │   ├── knn_model.py         # k-NN pipeline (impute, scale, k-NN) and grid search over k
    │   ├── dt_model.py          # Decision tree and grid search over depth and leaf size
    │   └── gradient_model.py    # Histogram gradient boosting
    ├── utils/
    │   ├── helper_functions.py  # Console output and step timing
    │   └── predict_output.py    # Predicts churn for the test file and writes the submission CSV
    └── visualization/
        ├── eda.py           # Exploratory plots
        └── performance.py   # Confusion matrices, metric comparison chart and ROC curves
```

The notebook is only for exploration. `main.py` is the entry point that reproduces the results.

## Running it

Create the environment with conda (Python 3.13), installing the package versions from `requirements.txt`:

```bash
conda create -n ml-final python=3.13 --file requirements.txt
conda activate ml-final
```

Run the pipeline from the project root:

```bash
python main.py
```

Plots open one at a time. Close each window to continue. The grid searches run on all CPU cores. The predictions are saved to `output/submission.csv` with one row per customer (`CustomerID`, `Churn` probability).

Each module in `src/` can also be run on its own from the project root, for example `python -m src.visualization.eda`. Running `python -m src.utils.predict_output` writes a test file to `output/do_not_use_me.csv`, which is not meant for submission.

## Dependencies

Listed with exact versions in `requirements.txt`:

- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn

## Use of AI

Claude (Anthropic) was used to help with:

- **Documentation:** writing this README and adding explanatory comments to the code.
- **Console output:** the helper functions in `src/utils/helper_functions.py` (`print_header`, `print_info`, `start_step`, `end_step`), which print each pipeline step with timing and line up the printed values so the output is easy to read.

---

_Note: I have reviewed and read through all of the code in this repository, including every part written with AI help, and I understand what each line of code does._
