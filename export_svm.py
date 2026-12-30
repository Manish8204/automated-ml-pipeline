"""Export the locally trained Iris pipeline for dependency-free browser inference."""
import json
from pathlib import Path
import joblib
from sklearn.datasets import load_iris

def export():
    bundle=joblib.load('models/best.joblib')
    pipeline=bundle['model']
    scaler,svm=pipeline.steps[0][1],pipeline.steps[1][1]
    assert bundle['name']=='svm' and svm.kernel=='rbf'
    params=dict(center=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
                gamma=float(svm._gamma),support=svm.support_vectors_.tolist(),
                dual=svm.dual_coef_.tolist(),intercept=svm.intercept_.tolist(),
                count=svm.n_support_.tolist(),scores=bundle['scores'])
    Path('iris.json').write_text(json.dumps(params,separators=(',',':')))
    x=load_iris().data
    Path('iris_check.json').write_text(json.dumps([x.tolist(),pipeline.predict(x).tolist()]))

if __name__=='__main__':
    export()
