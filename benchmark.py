"""New educational benchmark; not a reproduction of the original report or clinical tool."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, brier_score_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def prepare(data):
    data = data.copy()
    target = data.pop('Outcome')
    if not target.isin([0,1]).all() or target.nunique()!=2:
        raise ValueError('Expected binary outcomes with both classes')
    for col in ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']:
        data[col] = data[col].replace(0,np.nan)
    return data,target

def evaluate(data):
    X,y = prepare(data)
    Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
    model = make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=1000,random_state=42))
    model.fit(Xtr,ytr)
    probabilities = model.predict_proba(Xte)[:,1]
    return {'n_train':len(ytr),'n_test':len(yte),'roc_auc':roc_auc_score(yte,probabilities),'balanced_accuracy':balanced_accuracy_score(yte,probabilities>=.5),'brier':brier_score_loss(yte,probabilities)}

if __name__=='__main__':
    print(json.dumps(evaluate(pd.read_csv(Path(__file__).with_name('diabetes.csv'))),indent=2))
