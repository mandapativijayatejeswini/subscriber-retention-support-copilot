"""Part C: interpretable K-means segments, regularized spend regression, and revenue-risk ranking."""
from pathlib import Path
import json,numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score,r2_score,mean_absolute_error,mean_squared_error
from sklearn.model_selection import train_test_split,GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression,Ridge,Lasso
ROOT=Path(__file__).parent
CLUSTER=["tenure_months","hours_watched_per_week","monthly_recharge_inr"]
SPEND=["monthly_recharge_inr","tenure_months","hours_watched_per_week","hd_hours_per_week","sports_hours_per_week","channels_watched","support_calls_90d"]
ALPHAS=[.001,.01,.1,.5,1,2,3,10,30,100]
def run():
    """Create K-means profiles, compare spend estimators and rank the held-out test subscribers."""
    d=pd.read_csv(ROOT/"data/clean/subscribers.csv");scores=pd.read_csv(ROOT/"outputs/test_scores.csv")
    scaler=StandardScaler();z=scaler.fit_transform(d[CLUSTER]);diag=[];models={}
    for k in range(2,9):
      km=KMeans(n_clusters=k,n_init=10,random_state=42).fit(z)
      diag.append({"k":k,"inertia":float(km.inertia_),"silhouette":float(silhouette_score(z,km.labels_))});models[k]=km
    chosen=4;km=models[chosen];d["segment_id"]=km.labels_
    prof=d.groupby("segment_id").agg(size=("subscriber_id","size"),tenure_mean=("tenure_months","mean"),hours_mean=("hours_watched_per_week","mean"),monthly_mean=("monthly_recharge_inr","mean"),churn_rate=("churned","mean")).reset_index()
    premium=int(prof.loc[prof.monthly_mean.idxmax(),"segment_id"]);atrisk=int(prof.loc[prof.churn_rate.idxmax(),"segment_id"])
    names={}
    for _,row in prof.iterrows():
      sid=int(row.segment_id);names[sid]="Premium" if sid==premium else "At-Risk" if sid==atrisk else ("Value" if row.monthly_mean>=prof.monthly_mean.median() else "Budget")
    d["segment_name"]=d.segment_id.map(names);d[["subscriber_id","segment_id","segment_name"]].to_csv(ROOT/"outputs/segments.csv",index=False)
    new=scaler.transform([[4,15,520]])[0];dist=np.linalg.norm(km.cluster_centers_-new,axis=1);hand=int(np.argmin(dist));pred=int(km.predict(scaler.transform([[4,15,520]]))[0]);assert hand==pred
    stayed=d[d.churned.eq(0)].copy();target=pd.to_numeric(stayed.next_cycle_recharge_inr,errors="coerce");valid=target.notna();X=stayed.loc[valid,SPEND];y=target.loc[valid]
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.2,random_state=42)
    result={}
    signals=["hours_watched_per_week","hd_hours_per_week","sports_hours_per_week","channels_watched"];corr=d[signals].corr()
    result["usage_correlation_matrix"]=corr.to_dict()
    result["correlation_pairs_abs_gt_0_9"]=[{"feature_a":a,"feature_b":b,"correlation":float(corr.loc[a,b])} for i,a in enumerate(corr.columns) for b in corr.columns[i+1:] if abs(corr.loc[a,b])>.9]
    lin=Pipeline([("scale",StandardScaler()),("model",LinearRegression())]).fit(Xtr,ytr);lp=lin.predict(Xte)
    result["linear_regression"]={"test_r2":r2_score(yte,lp),"mae":mean_absolute_error(yte,lp),"rmse":mean_squared_error(yte,lp)**.5}
    for nm,pipe in [("ridge",Pipeline([("scale",StandardScaler()),("model",Ridge())])),("lasso",Pipeline([("scale",StandardScaler()),("model",Lasso(max_iter=10000))]))]:
      gs=GridSearchCV(pipe,{"model__alpha":ALPHAS},cv=5,scoring="r2").fit(Xtr,ytr);m=gs.best_estimator_;pr=m.predict(Xte);idx=gs.best_index_
      result[nm]={"best_alpha":gs.best_params_["model__alpha"],"cv_r2_mean":float(gs.cv_results_["mean_test_score"][idx]),"cv_r2_std":float(gs.cv_results_["std_test_score"][idx]),"test_r2":r2_score(yte,pr),"mae":mean_absolute_error(yte,pr),"rmse":mean_squared_error(yte,pr)**.5}
      if nm=="lasso":result[nm]["zero_coefficients"]=[f for f,c0 in zip(SPEND,m.named_steps["model"].coef_) if abs(c0)<1e-12]
    lin_coefs=[];ridge_coefs=[]
    for seed in range(5):
      sub=Xtr.sample(frac=.8,random_state=seed);yy=ytr.loc[sub.index]
      a=Pipeline([("scale",StandardScaler()),("model",LinearRegression())]).fit(sub,yy)
      b=Pipeline([("scale",StandardScaler()),("model",Ridge(alpha=30))]).fit(sub,yy)
      j=SPEND.index("hours_watched_per_week");lin_coefs.append(a.named_steps["model"].coef_[j]);ridge_coefs.append(b.named_steps["model"].coef_[j])
    result["coefficient_std_population"]={"linear":float(np.std(lin_coefs)),"ridge_alpha30":float(np.std(ridge_coefs))}
    ridge=Pipeline([("scale",StandardScaler()),("model",Ridge(alpha=result["ridge"]["best_alpha"]))]).fit(X,y)
    test=scores.merge(d,on="subscriber_id",how="left",suffixes=("_score",""));test["predicted_next_recharge_inr"]=ridge.predict(test[SPEND]).clip(0);test["revenue_at_risk_inr"]=test.churn_probability*test.predicted_next_recharge_inr
    top=test.sort_values("revenue_at_risk_inr",ascending=False).head(15)
    top[["subscriber_id","churn_probability","predicted_next_recharge_inr","revenue_at_risk_inr","segment_name","churned"]].to_csv(ROOT/"outputs/retention_priority.csv",index=False)
    report={"kmeans_diagnostics":diag,"chosen_k":chosen,"profiles":prof.to_dict("records"),"segment_names":names,"recommended_actions":{"At-Risk":"proactive retention/support outreach","Premium":"personalized loyalty review","Value":"bundle-fit review","Budget":"self-service plan education"},"new_subscriber":{"distances":dist.tolist(),"hand_nearest":hand,"predict":pred},"spend_models":result,"top15_risk_sum":float(top.revenue_at_risk_inr.sum()),"top15_churned":int(top.churned.sum()),"top15_rows":top[["subscriber_id","churn_probability","predicted_next_recharge_inr","revenue_at_risk_inr","segment_name","churned"]].to_dict("records")}
    (ROOT/"outputs/part_c_report.json").write_text(json.dumps(report,indent=2,default=float));print(json.dumps(report,indent=2,default=float))
if __name__=="__main__":run()
