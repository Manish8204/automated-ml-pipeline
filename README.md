# Iris classification API

[Open the interactive demo](https://manish8204-projects.radiantbrink128.chatgpt.site/#iris)

Change flower measurements and run the exported SVM in your browser. Recreate its parameters with `python export_svm.py` after training.

Use Python 3.12 in a fresh virtual environment. Run from this directory.

```sh
python -m pip install -r requirements.txt
python train.py
python smoke.py
python -m uvicorn app.main:app --port 8000
```

Open http://127.0.0.1:8000/docs and send raw positive measurements in centimetres. The trainer uses the Iris dataset bundled with scikit-learn. It fits each scaler on the training split, selects a model on the validation split and refits on all data before saving the pipeline. Validation scores are for selection only. Do not load joblib files from other sources. The legacy scripts are optional data exploration utilities.
