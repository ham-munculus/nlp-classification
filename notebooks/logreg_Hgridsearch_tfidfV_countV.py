import time

import numpy as np
import pandas as pd
from sklearn.experimental import enable_halving_search_cv as unused_import_1
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import (
    LogisticRegression,
    # SDGClassifier
)
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import HalvingGridSearchCV, train_test_split
from sklearn.pipeline import Pipeline

# Loading data and preparing variables
DATA_FILE = "../data/complaints.csv"
SAMPLE_SIZE = None  # set to integer for faster iteration, None for full dataset
MAX_FEATURES_GRID_SEARCH = 1000
MAX_FEATURES_FINAL_MODEL = 5000
CV_FOLDS = 3
N_JOBS = -1
RANDOM_STATE = 42
enable_halving_search_cv = unused_import_1  # noqa: F401 didn't work so this instead

print("=" * 40)
print("\nLoading data...\n")
print("=" * 40)
start_time = time.time()

try:
    complaints = pd.read_csv(DATA_FILE)
except Exception as e:
    print(f"Error reading CSV: {e}. Ensure filepath is correct.")
    exit()

# rename columns
complaints = complaints.rename(
    columns={
        "Consumer complaint narrative": "consumer_complaint_narrative",
        "Issue": "issue",
    }
)

# ensure no missing data
print("=" * 40)
print("\nData loaded and columns renamed.\nHandling any missing data now...\n")
print("=" * 40)

if (
    complaints["consumer_complaint_narrative"].isnull().sum() > 0
    or complaints["issue"].isnull().sum() > 0
):
    print("\n----Missing data found. Dropping rows with missing values...----")
    complaints = complaints.dropna(
        subset=["consumer_complaint_narrative", "issue"]
    )


# optional: sample the data for faster iteration
if SAMPLE_SIZE and SAMPLE_SIZE < len(complaints):
    print(f"\nSampling {SAMPLE_SIZE} rows from the data/")
    complaints = complaints.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE)


print("=" * 40)
print("\nPreparing data for model training...\n")
print("=" * 40)

predictor = "consumer_complaint_narrative"
target = "issue"

X = complaints[predictor]
y = complaints[target]

# ensure there are enough samples for class stratification
min_class_count = y.value_counts().min()
if min_class_count < CV_FOLDS:
    print(
        f"\nWarning: the smallest class only has {min_class_count} members",
        f" which is less than the number of cross-validation folds ({CV_FOLDS}).",
    )
    if min_class_count < 2:
        print("Error: smallest class < 2 members. Cannot stratify. Exiting. ")
        exit()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, test_size=0.2, random_state=RANDOM_STATE
)
print(f"\nData loading and preparation took {time.time() - start_time:.2f}s")
print(
    f"\nTraining data shape: {X_train.shape}",  # type: ignore
    f"\nTest data shape: {X_test.shape}",  # type: ignore
)

# build pipeline
print("=" * 40)
print("\nBuilding Pipeline...\n")
print("=" * 40)

pipeline = Pipeline(
    [
        ("vect", "passthrough"),  # placeholder will be replaced w/ gridsearch
        ("clf", LogisticRegression(max_iter=10000, random_state=RANDOM_STATE)),
        # Consider SGDClassifier for potentially faster training on large datasets
        # ("clf", SGDClassifier(loss='log_loss', random_state=RANDOM_STATE, max_iter=1000, tol=1e-3)),
    ]
)


# build gridsearch
print("=" * 40)
print("\nStarting Grid Search...\n")
print("=" * 40)
start_time = time.time()

param_grid = {
    "vect": [
        TfidfVectorizer(
            stop_words="english", max_features=MAX_FEATURES_GRID_SEARCH
        ),
        CountVectorizer(
            stop_words="english", max_features=MAX_FEATURES_GRID_SEARCH
        ),
    ],
    "vect__ngram_range": [(1, 1), (1, 2)],
    # Example: If using SGDClassifier, you might tune alpha
    # "clf__alpha": [0.0001, 0.001, 0.01],
}

# Use halving grid search
# factor controls how many candidtes are kept at each iteration
# min_resources can be set to 'smallest' or a specific number of samples
grid = HalvingGridSearchCV(
    pipeline,
    param_grid=param_grid,
    cv=CV_FOLDS,
    scoring="f1_macro",
    n_jobs=N_JOBS,
    factor=2,  # 2 is pretty aggressive
    min_resources="smallest",  # increase from here
    verbose=2,
    random_state=RANDOM_STATE,
)

print("=" * 40)
print("\nTraining model...\n")
print("=" * 40)

grid.fit(X_train, y_train)

print(f"\nGrid search completed in {time.time() - start_time:.2f}")

# Report Results
print("=" * 40)
print("\nBest Parameter results\n")
print("=" * 40)

best_params_from_grid = grid.best_params_
print(
    f"\n  Best Vectorizer type: {type(best_params_from_grid['vect']).__name__}"
)
print(f"\n  Best ngram_range: {best_params_from_grid['vect__ngram_range']}")
# Print other tuned parameters if any
# if 'clf__alpha' in best_params_from_grid:
# print(f"  Best clf__alpha: {best_params_from_grid['clf__alpha']}")


# retraining best model with optimal features
print("=" * 40)
print(f"\nRetraining best model with {MAX_FEATURES_FINAL_MODEL} features...\n")
print("=" * 40)

start_time = time.time()

# new pipeline with best model
best_model_pipeline = Pipeline(
    [
        (
            "vect",
            type(best_params_from_grid["vect"])(
                stop_words="english",
                ngram_range=best_params_from_grid["vect__ngram_range"],
                max_features=MAX_FEATURES_FINAL_MODEL,
            ),
        ),
        (
            "clf",
            LogisticRegression(
                max_iter=10000, random_state=RANDOM_STATE, solver="liblinear"
            ),
        ),
        # Or if SGD was used:
        # ("clf", SGDClassifier(loss='log_loss', random_state=RANDOM_STATE, max_iter=1000, tol=1e-3,
        # alpha=best_params_from_grid.get('clf__alpha', 0.0001))), # Use tuned alpha
    ]
)
print("\nBest model pipeline built. Training now...\n")
best_model_pipeline.fit(X_train, y_train)
print(f"\nFinal model training took {time.time() - start_time:.2f}s")

# evaluate on test set
print("\nEvaluating model on test set...\n")
y_pred = best_model_pipeline.predict(X_test)
print(
    f"\nClassification Report:\n{classification_report(y_true=y_test, y_pred=y_pred)}"
)
print(f"\nConfusion Matrix:\n{confusion_matrix(y_true=y_test, y_pred=y_pred)}")

# extract most influential words / phrases per class
print("\nExtracting most influential words/phrases per class...\n")
try:
    vect = best_model_pipeline.named_steps["vect"]
    clf = best_model_pipeline.named_steps["clf"]
    feat_names = vect.get_feature_names_out()
    coefs = clf.coef_
    classes = clf.classes_
    top_n = 10

    for idx, cls in enumerate(classes):
        if idx < coefs.shape[0]:
            top_idx = np.argsort(coefs[idx])[::-1][
                :top_n
            ]  # get top features for this class
            top_features = [feat_names[i] for i in top_idx]
            print(f"\nTop {top_n} features for class '{cls}':\n")
            print(top_features)
        else:
            print(f"Could not extract features for class '{cls}'")
except Exception as e:
    print(f"Error extracting features: {e}")

print("=" * 40)
print("\nDone!\n")
print("=" * 40)
