"""Rebuild the Iris model and its transformer together, without network access."""
from pathlib import Path
import os
from tempfile import NamedTemporaryFile
import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score

DEST = Path(__file__).resolve().parent / "models" / "best.joblib"

def train_models():
    x, y = load_iris(return_X_y=True)
    train_x, valid_x, train_y, valid_y = train_test_split(
        x, y, random_state=42, test_size=0.2, stratify=y)
    candidates = {
        "random_forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "logistic_regression": LogisticRegression(max_iter=500),
        "svm": SVC(kernel="rbf", probability=True, random_state=42)
    }
    scores = {}
    pipelines = {}
    for name, estimator in candidates.items():
        pipe = make_pipeline(StandardScaler(), estimator)
        pipe.fit(train_x, train_y)
        scores[name] = float(accuracy_score(valid_y, pipe.predict(valid_x)))
        pipelines[name] = pipe
    winner = max(scores, key=scores.get)
    production = pipelines[winner].fit(x, y)
    DEST.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=DEST.parent, delete=False) as tmp:
        joblib.dump({"model": production, "name": winner, "scores": scores}, tmp)
    os.replace(tmp.name, DEST)
    print("Validation scores for model selection", scores, "Selected", winner)
    return winner

if __name__ == "__main__":
    train_models()
