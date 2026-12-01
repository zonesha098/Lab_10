
import pandas as pd
from pathlib import Path
from io import StringIO
from contextlib import redirect_stdout

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


def create_preprocessor():

    numeric_features = [
        "age", "balance", "campaign", "previous"
    ]

    categorical_features = [
        "job", "education", "housing", "loan"
    ]

    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            ("categorical",
             OneHotEncoder(handle_unknown="ignore"),
             categorical_features)
        ]
    )


def main():

    folder = Path(__file__).resolve().parent

    # Read dataset
    data = pd.read_csv(
        folder / "bank.csv",
        sep=None,
        engine="python"
    )

    # Select input and target columns
    X = data[
        [
            "age", "balance", "campaign", "previous",
            "job", "education", "housing", "loan"
        ]
    ]

    y = data["y"].astype(str).str.strip().str.lower()

    print("COMPARISON OF KNN AND DECISION TREE")
    print("-----------------------------------")

    print("Dataset rows:", len(data))

    # First split: 60% training and 40% remaining
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.40,
        random_state=42,
        stratify=y
    )

    # Second split: 20% validation and 20% testing
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    print(
        "Train/validation/test rows:",
        len(X_train), "/", len(X_val), "/", len(X_test)
    )

    # Six candidate models
    candidates = [
        ("KNN", 3, KNeighborsClassifier(n_neighbors=3)),
        ("KNN", 5, KNeighborsClassifier(n_neighbors=5)),
        ("KNN", 9, KNeighborsClassifier(n_neighbors=9)),
        ("Decision Tree", 3,
         DecisionTreeClassifier(max_depth=3, random_state=42)),
        ("Decision Tree", 5,
         DecisionTreeClassifier(max_depth=5, random_state=42)),
        ("Decision Tree", 8,
         DecisionTreeClassifier(max_depth=8, random_state=42))
    ]

    results = []

    print("\nVALIDATION RESULTS")
    print("------------------")

    # Train and compare all six candidates
    for name, setting, classifier in candidates:

        model = Pipeline(
            steps=[
                ("preprocessing", create_preprocessor()),
                ("classifier", classifier)
            ]
        )

        model.fit(X_train, y_train)

        val_predictions = model.predict(X_val)

        val_f1 = f1_score(
            y_val,
            val_predictions,
            pos_label="yes",
            zero_division=0
        )

        results.append({
            "name": name,
            "setting": setting,
            "model": model,
            "f1": val_f1
        })

        if name == "KNN":
            setting_name = "n_neighbors"
        else:
            setting_name = "max_depth"

        print(
            f"{name} ({setting_name}={setting}): "
            f"Validation F1-score = {val_f1:.3f}"
        )

    # Select the candidate with the highest validation F1
    best_model = max(results, key=lambda item: item["f1"])

    print("\nCHOSEN CLASSIFIER")
    print("-----------------")
    print("Classifier:", best_model["name"])

    if best_model["name"] == "KNN":
        print("Selected n_neighbors:", best_model["setting"])
    else:
        print("Selected max_depth:", best_model["setting"])

    print("Best validation F1-score:", f"{best_model['f1']:.3f}")

    # Evaluate only the selected model on test data
    final_model = best_model["model"]

    test_predictions = final_model.predict(X_test)
    test_probabilities = final_model.predict_proba(X_test)

    positive_index = list(final_model.classes_).index("yes")

    cm = confusion_matrix(
        y_test,
        test_predictions,
        labels=["no", "yes"]
    )

    precision = precision_score(
        y_test,
        test_predictions,
        pos_label="yes",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        test_predictions,
        pos_label="yes",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        test_predictions,
        pos_label="yes",
        zero_division=0
    )

    roc = roc_auc_score(
        y_test,
        test_probabilities[:, positive_index]
    )

    print("\nFINAL TEST RESULTS")
    print("------------------")

    print("\nConfusion matrix (2 x 2):")
    print(cm)

    print("\nPrecision:", f"{precision:.3f}")
    print("Recall:", f"{recall:.3f}")
    print("F1-score:", f"{f1:.3f}")
    print("ROC-AUC:", f"{roc:.3f}")

    # Conclusion
    false_negatives = int(cm[1, 0])

    print("\nCONCLUSION")
    print("----------")

    print(
        f"The selected model missed {false_negatives} actual subscribers "
        "as false negatives."
    )

    print(
        f"Its recall is {recall:.3f}, which means it correctly identified "
        f"{recall * 100:.1f}% of actual subscribers. "
        "Higher recall means fewer actual subscribers are missed."
    )


# Capture program output
output = StringIO()

with redirect_stdout(output):
    main()

result_text = output.getvalue()

# Display results
print(result_text)

# Save results to text file
folder = Path(__file__).resolve().parent

with open(folder / "task3_results.txt", "w") as file:
    file.write(result_text)

print("Results saved in task3_results.txt")
