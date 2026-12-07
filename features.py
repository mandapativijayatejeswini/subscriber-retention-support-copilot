"""Shared subscriber feature engineering, consistently cut off at 2026-03-31."""
import pandas as pd
SNAP=pd.Timestamp("2026-03-31")
NUM=["tenure_months","age","add_on_count","monthly_recharge_inr","hours_watched_per_week","hd_hours_per_week","sports_hours_per_week","channels_watched","support_calls_90d","n_success_6m","n_failed_6m","recency_days"]
CAT=["city","plan_id","payment_mode","auto_renew"]
def features(subscribers,recharges):
    """Join subscriber-level successful/failed six-month counts and last-success recency."""
    s=subscribers.copy();r=recharges.copy()
    r["recharge_date"]=pd.to_datetime(r["recharge_date"],errors="coerce")
    r=r[(r.recharge_date<=SNAP)&(r.recharge_date>SNAP-pd.DateOffset(months=6))]
    ok=r[r.status.astype(str).str.lower().eq("success")]
    bad=r[r.status.astype(str).str.lower().eq("failed")]
    success=ok.groupby("subscriber_id").agg(n_success_6m=("recharge_id","count"),last=("recharge_date","max"))
    failed=bad.groupby("subscriber_id").recharge_id.count().rename("n_failed_6m")
    s=s.merge(success,left_on="subscriber_id",right_index=True,how="left").merge(failed,left_on="subscriber_id",right_index=True,how="left")
    s["n_success_6m"]=s["n_success_6m"].fillna(0).astype(int);s["n_failed_6m"]=s["n_failed_6m"].fillna(0).astype(int)
    s["recency_days"]=(SNAP-s["last"]).dt.days
    return s.drop(columns=["last"],errors="ignore")
