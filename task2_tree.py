
import pandas as pd
from pathlib import Path
from io import StringIO
from contextlib import redirect_stdout

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Main program
def main():

    folder = Path(__file__).resolve().parent

    # Read dataset
    data = pd.read_csv(
        folder / "bank.csv",
        sep=None,
        engine="python"
    )

    # Select input and target columns
    X = data[["balance", "campaign", "education", "marital"]]
    y = data["y"].astype(str).str.strip().str.lower()

    print("DECISION TREE CLIENT CLASSIFIER")
    print("--------------------------------")

    print("Dataset rows:", len(data))

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("Train/test rows:", len(X_train), "/", len(X_test))

    # Feature categories
    numeric_features = ["balance", "campaign"]
    categorical_features = ["education", "marital"]

    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            ("categorical",
             OneHotEncoder(handle_unknown="ignore"),
             categorical_features)
        ]
    )

    # Store results for comparison
    results = []

    # Train and evaluate depth 4 and depth 8
    for depth in [4, 8]:

        model = Pipeline(
            steps=[
                ("preprocessing", preprocessor),
                ("classifier", DecisionTreeClassifier(
                    max_depth=depth,
                    random_state=42
                ))
            ]
        )

        # Train model
        model.fit(X_train, y_train)

        # Predictions
        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)

        positive_index = list(model.classes_).index("yes")

        # Calculate metrics
        cm = confusion_matrix(
            y_test,
            predictions,
            labels=["no", "yes"]
        )

        precision = precision_score(
            y_test,
            predictions,
            pos_label="yes",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            pos_label="yes",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            pos_label="yes",
            zero_division=0
        )

        roc = roc_auc_score(
            y_test,
            probabilities[:, positive_index]
        )

        results.append({
            "depth": depth,
            "cm": cm,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "roc": roc
        })

    # Display both model results
    for result in results:

        print(f"\nRESULTS FOR DEPTH {result['depth']}")
        print("-----------------------------")

        print("\nConfusion matrix (2 x 2):")
        print(result["cm"])

        print("\nPrecision:", f"{result['precision']:.3f}")
        print("Recall:", f"{result['recall']:.3f}")
        print("F1-score:", f"{result['f1']:.3f}")
        print("ROC-AUC:", f"{result['roc']:.3f}")

    # Comparison table
    print("\nCOMPARISON TABLE")
    print("----------------")

    print(f"{'Depth':<12}{'F1-score':<15}{'ROC-AUC'}")

    for result in results:
        print(
            f"{result['depth']:<12}"
            f"{result['f1']:<15.3f}"
            f"{result['roc']:.3f}"
        )

    # Find better depth using test F1
    if results[0]["f1"] > results[1]["f1"]:
        better_depth = 4
    elif results[1]["f1"] > results[0]["f1"]:
        better_depth = 8
    else:
        better_depth = None

    if better_depth is not None:
        print(
            f"\nDepth {better_depth} has the better test F1-score."
        )
    else:
        print("\nBoth depths have the same test F1-score.")


# Capture output
output = StringIO()

with redirect_stdout(output):
    main()

result_text = output.getvalue()

# Display output
print(result_text)

# Save results
folder = Path(__file__).resolve().parent

with open(folder / "task2_results.txt", "w") as file:
    file.write(result_text)

print("Results saved in task2_results.txt")
