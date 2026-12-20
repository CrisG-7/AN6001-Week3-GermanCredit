"""Rebuild the two-input model from the Week 3 Gradio example.

For local use, run python train.py /path/to/german_credit.csv.
The app only needs the fitted file at runtime. Keep course data out of the repo.
"""
from pathlib import Path
import sys
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

HERE = Path(__file__).resolve().parent


def train(csv_path):
    df = pd.read_csv(csv_path)
    X = df[["Age", "Credit Amount"]]
    y = df["Creditability"]
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    models = {
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
        ),
        "Decision tree": DecisionTreeClassifier(
            max_depth=4, min_samples_leaf=15, random_state=42
        ),
        "Random forest": RandomForestClassifier(
            n_estimators=150, max_depth=5, min_samples_leaf=10, random_state=42
        ),
    }
    scores = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        proba = model.predict_proba(X_val)[:, list(model.classes_).index(1)]
        scores.append({
            "Model": name,
            "Accuracy": accuracy_score(y_val, pred),
            "F1": f1_score(y_val, pred),
            "ROC-AUC": roc_auc_score(y_val, proba),
        })
    table = pd.DataFrame(scores).sort_values("ROC-AUC", ascending=False)
    print(table.to_string(index=False))
    best = table.iloc[0]["Model"]
    print("Selected by validation ROC-AUC:", best)
    # Keep the classroom split. The validation score was used for model
    # selection, so it is not an independent estimate of future performance.
    joblib.dump(models[best], HERE / "creditability_model.joblib", compress=3)


if __name__ == "__main__":
    train(sys.argv[1] if len(sys.argv) > 1 else "german_credit.csv")
