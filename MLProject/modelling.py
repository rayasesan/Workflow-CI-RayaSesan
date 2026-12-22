"""Re-training model Titanic untuk MLflow Project (dijalankan oleh GitHub Actions)."""
import argparse
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

HERE = Path(__file__).parent

parser = argparse.ArgumentParser()
parser.add_argument("--n-estimators", type=int, default=200)
parser.add_argument("--max-depth", type=int, default=6)
args = parser.parse_args()

mlflow.sklearn.autolog(log_models=False)  # model disimpan manual di bawah

df = pd.read_csv(HERE / "titanic_preprocessed" / "titanic_processed.csv")
X, y = df.drop(columns="Survived"), df["Survived"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

with mlflow.start_run() as run:
    model = RandomForestClassifier(
        n_estimators=args.n_estimators, max_depth=args.max_depth, random_state=42
    )
    model.fit(X_train, y_train)
    accuracy = model.score(X_test, y_test)
    mlflow.log_metric("test_accuracy", accuracy)
    # SQLAlchemy 2.1+ tidak kompatibel dengan MLflow 2.19, jadi dikunci juga di image Docker
    mlflow.sklearn.log_model(
        model, "model",
        signature=infer_signature(X_train, model.predict(X_train)),
        extra_pip_requirements=["SQLAlchemy==2.0.45", "setuptools<81"],
    )

# Dibaca langkah berikutnya di workflow untuk menemukan artefak run ini
(HERE / "run_id.txt").write_text(run.info.run_id)
print(f"Run ID: {run.info.run_id} | Test accuracy: {accuracy:.4f}")
