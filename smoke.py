from fastapi.testclient import TestClient
from app.main import app
c = TestClient(app)
assert c.get('/health').json()['ready']
sample = dict(sepal_length=5.1,sepal_width=3.5,petal_length=1.4,petal_width=0.2)
output=c.post('/predict',json=sample).json()
assert output['prediction']==0 and 0<=output['confidence']<=1,output
assert c.post('/predict',json=dict(sample,petal_width=0)).status_code==422
print('Iris classification and validation passed')
