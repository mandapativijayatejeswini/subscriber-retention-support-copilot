from pathlib import Path
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from features import features
ROOT=Path(__file__).parent
def run():
 d=features(pd.read_csv(ROOT/"data/clean/subscribers.csv"),pd.read_csv(ROOT/"data/clean/recharges.csv"));cols=["tenure_months","monthly_recharge_inr","hours_watched_per_week","support_calls_90d","n_failed_6m","add_on_count"];x=d[cols].fillna(d[cols].median())
 d["cluster"]=KMeans(n_clusters=4,random_state=42,n_init=10).fit_predict(StandardScaler().fit_transform(x));order=d.groupby("cluster").monthly_recharge_inr.mean().sort_values().index;names=dict(zip(order,["Budget","Value","Premium","High-value"]));d["segment"]=d.cluster.map(names)
 target=pd.to_numeric(d.next_cycle_recharge_inr,errors="coerce");valid=target.notna();reg=RandomForestRegressor(n_estimators=150,min_samples_leaf=3,random_state=42).fit(x.loc[valid],target.loc[valid]);d["predicted_next_spend_inr"]=reg.predict(x).clip(0)
 p=pd.read_csv(ROOT/"outputs/test_scores.csv").merge(d[["subscriber_id","segment","predicted_next_spend_inr"]],on="subscriber_id");p["expected_revenue_at_risk_inr"]=p.churn_probability*p.predicted_next_spend_inr;p=p.sort_values("expected_revenue_at_risk_inr",ascending=False)
 d[["subscriber_id","segment"]].to_csv(ROOT/"outputs/segments.csv",index=False);p.to_csv(ROOT/"outputs/retention_priority.csv",index=False)
if __name__=="__main__":run()
