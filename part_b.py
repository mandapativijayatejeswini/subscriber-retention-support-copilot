from pathlib import Path
import pandas as pd,numpy as np,joblib
from sklearn.model_selection import train_test_split,GridSearchCV,StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import *
from features import features,NUM,CAT
ROOT=Path(__file__).parent
def run():
 d=features(pd.read_csv(ROOT/"data/clean/subscribers.csv"),pd.read_csv(ROOT/"data/clean/recharges.csv"));y=d.churned.astype(int);X=d[NUM+CAT].copy()
 X[NUM]=X[NUM].apply(pd.to_numeric,errors="coerce")
 xv,xt,yv,yt=train_test_split(X,y,test_size=.2,stratify=y,random_state=42);tr,va,ytr,yva=train_test_split(xv,yv,test_size=.25,stratify=yv,random_state=42)
 prep=ColumnTransformer([("num",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),NUM),("cat",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),CAT)])
 log=Pipeline([("prep",prep),("model",LogisticRegression(max_iter=1000))]).fit(tr,ytr);print("Logistic",accuracy_score(yva,log.predict(va)),precision_score(yva,log.predict(va)),recall_score(yva,log.predict(va)),f1_score(yva,log.predict(va)))
 pipe=Pipeline([("prep",prep),("model",RandomForestClassifier(random_state=42))]);grid=GridSearchCV(pipe,{"model__n_estimators":[100,200],"model__max_depth":[None,6,10],"model__min_samples_leaf":[1,3]},cv=StratifiedKFold(5,shuffle=True,random_state=42),scoring="f1",n_jobs=-1).fit(tr,ytr)
 model=grid.best_estimator_;prob=model.predict_proba(va)[:,1];ts=np.arange(.1,.81,.01);cost=[1200*np.sum((prob>=t)&(yva.to_numpy()==0))+300*np.sum((prob<t)&(yva.to_numpy()==1)) for t in ts];threshold=float(ts[np.argmin(cost)])
 model.fit(xv,yv);pt=model.predict_proba(xt)[:,1];pred=(pt>=threshold).astype(int);print("best",grid.best_params_,"threshold",threshold,"test",accuracy_score(yt,pred),f1_score(yt,pred))
 (ROOT/"outputs").mkdir(exist_ok=True);joblib.dump(model,ROOT/"outputs/churn_model.joblib");pd.DataFrame({"subscriber_id":d.loc[xt.index,"subscriber_id"],"actual":yt,"churn_probability":pt}).to_csv(ROOT/"outputs/test_scores.csv",index=False);(ROOT/"outputs/threshold.txt").write_text(str(threshold))
if __name__=="__main__":run()
