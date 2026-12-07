"""Leakage-aware churn modelling, validation-only model/threshold selection and final held-out test evaluation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from features import features, NUM, CAT
ROOT=Path(__file__).parent
LEAK=["closure_request_logged","next_cycle_recharge_inr"]
def make_preprocessor(numeric=NUM,categorical=CAT):
    """Build train-fitted numeric and categorical preprocessing."""
    return ColumnTransformer([
      ("num",Pipeline([("imputer",SimpleImputer(strategy="median")),("scaler",StandardScaler())]),numeric),
      ("cat",Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),("onehot",OneHotEncoder(handle_unknown="ignore"))]),categorical)])
def cost(y,prob,t):
    """Return asymmetric retention decision cost at probability cutoff t."""
    pred=np.asarray(prob)>=t;y=np.asarray(y)
    return int(1200*np.sum((y==1)&(~pred))+300*np.sum((y==0)&pred))
def run():
    """Execute Part B and persist selected pipeline plus 480 untouched test scores."""
    subs=pd.read_csv(ROOT/"data/clean/subscribers.csv");rech=pd.read_csv(ROOT/"data/clean/recharges.csv")
    d=features(subs,rech);y=d.churned.astype(int);X=d[NUM+CAT].copy()
    for c in NUM:X[c]=pd.to_numeric(X[c],errors="coerce")
    Xdev,Xtest,ydev,ytest=train_test_split(X,y,test_size=.2,stratify=y,random_state=42)
    Xtrain,Xval,ytrain,yval=train_test_split(Xdev,ydev,test_size=.25,stratify=ydev,random_state=42)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42);prep=make_preprocessor()
    baseline=Pipeline([("prep",clone(prep)),("model",RandomForestClassifier(n_estimators=100,random_state=42))])
    # Leakage experiment is deliberately isolated and never considered for selection.
    leak_num=NUM+["next_cycle_recharge_inr"];leak_cat=CAT+["closure_request_logged"]
    leakX=d[leak_num+leak_cat].copy();leakX[leak_num]=leakX[leak_num].apply(pd.to_numeric,errors="coerce")
    ltr,lva=leakX.loc[Xtrain.index],leakX.loc[Xval.index]
    lp=Pipeline([("prep",make_preprocessor(leak_num,leak_cat)),("model",RandomForestClassifier(n_estimators=100,random_state=42))]).fit(ltr,ytrain)
    leak_pred=lp.predict(lva)
    baseline.fit(Xtrain,ytrain);no_pred=baseline.predict(Xval)
    report={"split":{"train":len(Xtrain),"validation":len(Xval),"test":len(Xtest),"churn_train":int(ytrain.sum()),"churn_validation":int(yval.sum()),"churn_test":int(ytest.sum())},
      "leakage":{"accuracy":accuracy_score(yval,leak_pred),"f1":f1_score(yval,leak_pred)},
      "baseline_rf":{"train_accuracy":accuracy_score(ytrain,baseline.predict(Xtrain)),"validation_accuracy":accuracy_score(yval,no_pred),"validation_f1":f1_score(yval,no_pred)},
      "majority":{"accuracy":accuracy_score(yval,np.zeros(len(yval))),"f1":f1_score(yval,np.zeros(len(yval)))},
      "models":{}}
    # preprocessing fit only on train; confirm transform has no missing values.
    prep.fit(Xtrain,ytrain);Xt=prep.transform(Xtrain);report["preprocess"]={"columns":int(Xt.shape[1]),"median_age":float(prep.named_transformers_["num"].named_steps["imputer"].statistics_[NUM.index("age")]),"scaler_mean_tenure":float(prep.named_transformers_["num"].named_steps["scaler"].mean_[NUM.index("tenure_months")]),"full_mean_tenure":float(pd.to_numeric(X.tenure_months).mean()),"no_missing_after_transform":bool(np.isfinite(Xt.toarray() if hasattr(Xt,"toarray") else Xt).all())}
    lr=Pipeline([("prep",make_preprocessor()),("model",LogisticRegression(max_iter=1000))]).fit(Xtrain,ytrain)
    p=lr.predict_proba(Xval)[:,1];report["logistic_validation"]={"accuracy":accuracy_score(yval,lr.predict(Xval)),"precision":precision_score(yval,lr.predict(Xval)),"recall":recall_score(yval,lr.predict(Xval)),"f1":f1_score(yval,lr.predict(Xval))}
    dt=Pipeline([("prep",make_preprocessor()),("model",DecisionTreeClassifier(random_state=42))]).fit(Xtrain,ytrain)
    report["decision_tree"]={"train_accuracy":accuracy_score(ytrain,dt.predict(Xtrain)),"validation_f1":f1_score(yval,dt.predict(Xval)),"depth_sweep":[]}
    for depth in range(1,11):
      m=Pipeline([("prep",make_preprocessor()),("model",DecisionTreeClassifier(max_depth=depth,random_state=42))]).fit(Xtrain,ytrain)
      report["decision_tree"]["depth_sweep"].append({"depth":depth,"train_accuracy":accuracy_score(ytrain,m.predict(Xtrain)),"validation_f1":f1_score(yval,m.predict(Xval))})
    report["decision_tree"]["unrestricted_train_accuracy"]=accuracy_score(ytrain,dt.predict(Xtrain))
    report["decision_tree"]["unrestricted_validation_f1"]=f1_score(yval,dt.predict(Xval))
    grids={
      "logistic":(Pipeline([("prep",make_preprocessor()),("model",LogisticRegression(max_iter=1000))]),{"model__C":[.01,.1,1,10,100]}),
      "random_forest":(Pipeline([("prep",make_preprocessor()),("model",RandomForestClassifier(random_state=42))]),{"model__n_estimators":[50,100,150],"model__max_depth":[3,4,5,6,8],"model__max_features":[3,4,5]})}
    best={}
    for name,(pipe,param) in grids.items():
      gs=GridSearchCV(pipe,param,cv=cv,scoring="f1",n_jobs=-1,return_train_score=False).fit(Xtrain,ytrain)
      best[name]=gs.best_estimator_;idx=gs.best_index_
      report["models"][name]={"params":gs.best_params_,"cv_f1_mean":float(gs.cv_results_["mean_test_score"][idx]),"cv_f1_std":float(gs.cv_results_["std_test_score"][idx]),"combinations":len(gs.cv_results_["params"]),"fits":len(gs.cv_results_["params"])*5}
    threshold_grid=np.round(np.arange(.10,.901,.05),2)
    for name,model in best.items():
      pv=model.predict_proba(Xval)[:,1];curve=[{"threshold":float(t),"cost":cost(yval,pv,t)} for t in threshold_grid];choice=min(curve,key=lambda z:z["cost"])
      report["models"][name]["validation_cost_curve"]=curve;report["models"][name]["chosen_threshold"]=choice["threshold"];report["models"][name]["validation_cost"]=choice["cost"]
    selected=min(best,key=lambda n:report["models"][n]["validation_cost"]);threshold=report["models"][selected]["chosen_threshold"]
    final=clone(best[selected]).fit(Xdev,ydev);ptest=final.predict_proba(Xtest)[:,1];pred=(ptest>=threshold).astype(int);tn,fp,fn,tp=confusion_matrix(ytest,pred,labels=[0,1]).ravel()
    report["selected_model"]=selected;report["selected_threshold"]=threshold;report["test"]={"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp),"precision":precision_score(ytest,pred),"recall":recall_score(ytest,pred),"f1":f1_score(ytest,pred),"cost":cost(ytest,ptest,threshold),"no_action_cost":int(1200*ytest.sum()),"offer_all_cost":int(300*(ytest==0).sum()+0*(ytest==1).sum())}
    # Refit model comparison final on development rows; persist only selected pipeline.
    joblib.dump(final,ROOT/"outputs/churn_model.joblib");reloaded=joblib.load(ROOT/"outputs/churn_model.joblib");assert np.array_equal((reloaded.predict_proba(Xtest)[:,1]>=threshold).astype(int),pred)
    out=pd.DataFrame({"subscriber_id":d.loc[Xtest.index,"subscriber_id"].values,"churn_probability":ptest,"churned":ytest.values});out.to_csv(ROOT/"outputs/test_scores.csv",index=False)
    report["feature_importance_top5"]=[]
    rf=best["random_forest"].fit(Xdev,ydev);names=rf.named_steps["prep"].get_feature_names_out();imp=rf.named_steps["model"].feature_importances_
    report["feature_importance_top5"]=[{"feature":str(names[i]),"importance":float(imp[i])} for i in np.argsort(imp)[-5:][::-1]]
    log_final=clone(best["logistic"]).fit(Xdev,ydev)
    fn=log_final.named_steps["prep"].get_feature_names_out();coef=log_final.named_steps["model"].coef_[0]
    report["logistic_coefficients"]={target:{"feature":str(fn[i]),"coefficient":float(coef[i]),"sign":"positive" if coef[i]>0 else "negative" if coef[i]<0 else "zero"} for target in ["support_calls_90d","tenure_months","n_failed_6m"] for i in range(len(fn)) if fn[i].endswith(target)}
    (ROOT/"outputs/part_b_report.json").write_text(json.dumps(report,indent=2))
    (ROOT/"outputs/threshold.txt").write_text(str(threshold))
    print(json.dumps(report,indent=2))
if __name__=="__main__":run()
