
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Read dataset
folder = Path(__file__).resolve().parent
data = pd.read_csv(folder / "bank.csv", sep=None, engine="python")

# Select input and output columns
X = data[["age", "balance", "job", "housing"]]
y = data["y"].astype(str).str.strip().str.lower()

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

# Select numeric and categorical columns
numeric_features = ["age", "balance"]
categorical_features = ["job", "housing"]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ]
)

# Create KNN pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("knn", KNeighborsClassifier(n_neighbors=3))
])

# Train model
model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)

positive_index = list(model.classes_).index("yes")

# Evaluation
cm = confusion_matrix(y_test, predictions, labels=["no", "yes"])

precision = precision_score(
    y_test, predictions, pos_label="yes", zero_division=0
)

recall = recall_score(
    y_test, predictions, pos_label="yes", zero_division=0
)

f1 = f1_score(
    y_test, predictions, pos_label="yes", zero_division=0
)

roc = roc_auc_score(
    y_test,
    probabilities[:, positive_index]
)

# Display results
print("\nConfusion matrix (2 x 2):")
print(cm)

print("\nPrecision:", f"{precision:.3f}")
print("Recall:", f"{recall:.3f}")
print("F1-score:", f"{f1:.3f}")
print("ROC-AUC:", f"{roc:.3f}")

print("\nFalse Positive (FP): The model predicts that a customer")
print("will subscribe, but the customer actually does not subscribe.")

print("\nFalse Negative (FN): The model predicts that a customer")
print("will not subscribe, but the customer actually subscribes.")

# Save results
with open(folder / "task1_results.txt", "w") as file:
    file.write(f"Dataset rows: {len(data)}\n")
    file.write(f"Train/test rows: {len(X_train)} / {len(X_test)}\n")
    file.write("\nConfusion matrix (2 x 2):\n")
    file.write(str(cm) + "\n")
    file.write(f"\nPrecision: {precision:.3f}\n")
    file.write(f"Recall: {recall:.3f}\n")
    file.write(f"F1-score: {f1:.3f}\n")
    file.write(f"ROC-AUC: {roc:.3f}\n")
    file.write("\nFalse Positive (FP): The model predicts that a customer\n")
    file.write("will subscribe, but the customer actually does not subscribe.\n")
    file.write("\nFalse Negative (FN): The model predicts that a customer\n")
    file.write("will not subscribe, but the customer actually subscribes.\n")

print("\nResults saved in task1_results.txt")
