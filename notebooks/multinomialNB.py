import os
import sys
import webbrowser
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

STATE = 42


def load_data(filepath: str):
    print("=" * 80)
    print("Loading data...")
    print("=" * 80)

    try:
        data = pd.read_csv(filepath, header=1, names=["text", "label"])
    except Exception as e:
        print(f"Error reading file: {e}")
        sys.exit(1)
    data: pd.DataFrame = data.dropna()
    print(data.head(), data.columns)
    print(data["label"].value_counts())
    print(data.head(2), data.tail(2))
    return data


def process_data(data: pd.DataFrame) -> Any:
    print("=" * 80)
    print("\nProcessing data...\n")
    print("=" * 80)

    X = data["text"]
    y = data["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=STATE
    )
    return X_train, X_test, y_train, y_test


def build_model(X_train, X_test, y_train, y_test) -> Pipeline:
    print("=" * 80)
    print("\nBuilding and training model...\n")
    print("=" * 80)

    model = Pipeline(
        [
            ("vect", TfidfVectorizer(ngram_range=(1, 3), min_df=20)),
            ("clf", MultinomialNB()),
        ]
    )
    model.fit(X_train, y_train)
    return model


def cross_validation(fitted_model, X_test, y_test):
    print("=" * 80)
    print("\nEvaluation and cross validation...\n")
    print("=" * 80)

    y_pred = fitted_model.predict(X_test)
    y_pred_proba = fitted_model.predict_proba(X_test)
    print("\nCLASSIFICATION REPORT\n")
    print(classification_report(y_true=y_test, y_pred=y_pred))
    print("\nCONFUSION MATRIX\n")
    print(confusion_matrix(y_true=y_test, y_pred=y_pred))
    results_df = pd.DataFrame(
        {
            "text": X_test.values,
            "label": y_test.values,
            "prediction": y_pred,
        },
        index=X_test.index,
    )

    # This tells you the model's confidence in its own prediction
    results_df["confidence_in_prediction"] = y_pred_proba.max(axis=1)

    class_labels = fitted_model.classes_
    for i, class_label in enumerate(class_labels):
        col_name = (
            f"proba_{class_label.replace(' ', '_').replace('/', '_').lower()}"
        )
        results_df[col_name] = y_pred_proba[:, i]

    print("\n" + "=" * 80)
    print("\nSample of Results with Probabilities:\n")
    print("=" * 80)
    # print(results_df.head())
    with pd.option_context(
        "display.max_rows",
        10,
        "display.max_columns",
        None,
        "display.width",
        200,
        "display.max_colwidth",
        70,
    ):
        print(results_df.head())

    # --- Save to HTML and Auto-Open ---
    html_output_filename = "classification_results.html"
    # Get absolute path to ensure webbrowser can find it
    html_output_path = os.path.abspath(html_output_filename)

    try:
        # Consider which part of the DataFrame to save
        # For very large results_df, you might want to save only .head(N) or a sample
        df_for_html = results_df  # Or results_df.head(200) for example

        # Basic HTML table with some styling
        # Using escape=False can be a security risk if 'text' contains malicious HTML/JS.
        # If 'text' is purely user-generated plain text, it's generally okay.
        # Otherwise, consider a sanitization library or keep escape=True (default).
        html_content = df_for_html.to_html(escape=False, index=True, border=1)

        text_column_css_width = "120ch"

        with open(html_output_path, "w", encoding="utf-8") as f:
            f.write(
                "<!DOCTYPE html><html><head><meta charset='UTF-8'><title>Model Classification Results</title>"
            )
            f.write("<style>")
            f.write("body { font-family: Arial, sans-serif; margin: 20px; }")
            f.write("h1 { text-align: center; color: #333; }")
            f.write(
                "table { border-collapse: collapse; width: 100%; margin-top: 20px; table-layout: fixed; }"
            )  # Added table-layout: fixed
            f.write(
                "th, td { border: 1px solid #ddd; padding: 10px 12px; text-align: left; word-wrap: break-word; }"
            )  # word-wrap is an alias for overflow-wrap
            f.write("th { background-color: #f0f0f0; font-weight: bold; }")
            f.write("tr:nth-child(even) { background-color: #f9f9f9; }")
            f.write("tr:hover { background-color: #f1f1f1; }")
            # Style for the text column (assuming it's the first column)
            # If 'text' is not the first column, you'll need a more specific selector
            # or add a class to the 'text' cells/column via Pandas Styler.
            f.write(
                f"td:first-child {{ width: {text_column_css_width}; overflow-wrap: break-word; }}"
            )
            # Style for other columns to take remaining space or have their own widths
            f.write(
                "td:not(:first-child) { width: auto; }"
            )  # Or set specific widths for other columns
            f.write("</style></head><body>")
            f.write(
                f"<h1>Classification Results (Displaying {len(df_for_html)} Samples)</h1>"
            )
            f.write(html_content)
            f.write("</body></html>")

        print(f"\n[INFO] Results saved to HTML: {html_output_path}")

        # Automatically open the HTML file in the default web browser
        webbrowser.open(f"file://{html_output_path}")  # Use file:// protocol
        print(
            f"[INFO] Attempting to open {html_output_path} in your web browser..."
        )

    except Exception as e:
        print(f"Error during HTML generation or opening: {e}")

    # --- Analysis of One Misclassified Example Per True Category ---
    # (This section can remain as it was, printing to console)
    print("\n" + "=" * 80)
    print("ONE MISCLASSIFIED EXAMPLE FROM EACH TRUE CATEGORY (Console Output):")
    print("=" * 80)
    unique_true_labels_in_test = y_test.unique()
    for true_label_category in unique_true_labels_in_test:
        print(f"\n--- Examining True Category: '{true_label_category}' ---")
        misclassified_samples_for_category = results_df[
            (results_df["label"] == true_label_category)
            & (results_df["label"] != results_df["prediction"])
        ]
        if not misclassified_samples_for_category.empty:
            example = misclassified_samples_for_category.iloc[0]
            print(f'  Original Text:\n    "{example["text"][:300]}..."')
            print(f"  True Label    : {example['label']}")
            print(f"  Predicted as  : {example['prediction']}")
        else:
            print(
                f"  No misclassified examples found for true category: '{true_label_category}'"
            )
        print("-" * 40)
    return


def main():
    filepath = "../data/complaints.csv"

    data = load_data(filepath)
    X_train, X_test, y_train, y_test = process_data(data)
    fitted_model = build_model(X_train, X_test, y_train, y_test)
    cross_validation(fitted_model, X_test, y_test)

    print("=" * 80)
    print("\n" + " " * 37 + "DONE!\n")
    print("=" * 80)
    return


if __name__ == "__main__":
    main()
