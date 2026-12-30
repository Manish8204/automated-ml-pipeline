from pathlib import Path
import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict

app = FastAPI(title="Iris classifier")
path = Path(__file__).resolve().parents[1] / "models" / "best.joblib"
# Only load the file generated locally with train.py.
bundle = joblib.load(path) if path.is_file() else None

class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    sepal_length: float = Field(gt=0)
    sepal_width: float = Field(gt=0)
    petal_length: float = Field(gt=0)
    petal_width: float = Field(gt=0)

@app.get("/")
@app.get("/health")
def health():
    return {"ready": bool(bundle), "model": bundle["name"] if bundle else None, "docs": "/docs"}

@app.post("/predict")
def predict(r: PredictionRequest):
    if not bundle:
        raise HTTPException(503, "Run python train.py and restart the server.")
    model = bundle["model"]
    x = [[r.sepal_length, r.sepal_width, r.petal_length, r.petal_width]]
    pred = int(model.predict(x)[0])
    idx = list(model.classes_).index(pred)
    return {"prediction":pred, "confidence":float(model.predict_proba(x)[0,idx])}
