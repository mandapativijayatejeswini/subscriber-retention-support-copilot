import pandas as pd
SNAP=pd.Timestamp("2026-03-31")
NUM=["tenure_months","age","add_on_count","monthly_recharge_inr","hours_watched_per_week","hd_hours_per_week","sports_hours_per_week","channels_watched","support_calls_90d","n_success_6m","n_failed_6m","recency_days"]
CAT=["city","plan_id","payment_mode","auto_renew"]
def features(subscribers,recharges):
 s=subscribers.copy();r=recharges.copy();r["recharge_date"]=pd.to_datetime(r.recharge_date,errors="coerce")
 ok=r[r.status.eq("success")].groupby("subscriber_id").agg(n_success_6m=("recharge_id","count"),last=("recharge_date","max"))
 bad=r[r.status.eq("failed")].groupby("subscriber_id").recharge_id.count().rename("n_failed_6m")
 s=s.merge(ok,left_on="subscriber_id",right_index=True,how="left").merge(bad,left_on="subscriber_id",right_index=True,how="left")
 s["n_success_6m"]=s.n_success_6m.fillna(0);s["n_failed_6m"]=s.n_failed_6m.fillna(0);s["recency_days"]=(SNAP-s["last"]).dt.days
 return s.drop(columns=["last"],errors="ignore")
