"""Audit, clean and persist the synthetic source exports, then execute/report the four SQL exercises."""
from pathlib import Path
import sqlite3,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).parent
def audit(df):
    """Return table shape, exact duplicate count, and per-column missing counts/percentages."""
    return {"shape":list(df.shape),"exact_duplicates":int(df.duplicated().sum()),"columns":{c:{"dtype":str(df[c].dtype),"missing":int(df[c].isna().sum()),"missing_pct":round(float(df[c].isna().mean()*100),3)} for c in df}}
def run():
    """Clean raw tables without imputing nulls, persist CSV/SQLite, execute SQL and write audit."""
    raw=ROOT/"data/raw";clean=ROOT/"data/clean";clean.mkdir(parents=True,exist_ok=True);(ROOT/"outputs").mkdir(parents=True,exist_ok=True)
    s=pd.read_csv(raw/"subscribers.csv");r=pd.read_csv(raw/"recharges.csv");p=pd.read_csv(raw/"plans.csv")
    report={"raw_subscribers":audit(s),"raw_recharges":audit(r),"raw_checkpoints":{
      "distinct_subscriber_ids":int(s.subscriber_id.nunique()),"distinct_recharge_ids":int(r.recharge_id.nunique()),
      "distinct_city_spellings":int(s.city.nunique()),"distinct_auto_renew_spellings":int(s.auto_renew.nunique()),
      "non_plain_numeric_amounts":int(pd.to_numeric(r.amount_inr.astype(str).str.replace(",","",regex=False).str.replace("₹","",regex=False),errors="coerce").isna().sum()),
      "orphan_subscriber_rows":int((~r.subscriber_id.isin(s.subscriber_id)).sum()),
      "blank_age":int(s.age.isna().sum()),"age_outside_10_100":int((pd.to_numeric(s.age,errors="coerce").notna() & ~pd.to_numeric(s.age,errors="coerce").between(10,100)).sum()),
      "blank_payment_mode":int(s.payment_mode.isna().sum()),"blank_next_cycle_target":int(s.next_cycle_recharge_inr.isna().sum())}}
    subscriber_duplicates_removed=int(s.duplicated().sum());recharge_duplicates_removed=int(r.duplicated().sum())
    s=s.drop_duplicates().copy()
    city_original=s.city.astype("string").str.strip()
    age_numeric=pd.to_numeric(s.age,errors="coerce");invalid_age_count=int((age_numeric.notna() & ~age_numeric.between(10,100)).sum())
    citymap={"mumbai":"Mumbai","bombay":"Mumbai","delhi":"Delhi","new delhi":"Delhi","chennai":"Chennai","madras":"Chennai","bengaluru":"Bengaluru","bangalore":"Bengaluru","hyderabad":"Hyderabad","hyd":"Hyderabad","pune":"Pune","kolkata":"Kolkata","calcutta":"Kolkata"}
    s["city"]=city_original.str.strip().str.lower().map(citymap);city_values_changed=int((city_original.astype(str)!=s.city.astype(str)).sum())
    renew_original=s.auto_renew.astype("string")
    s["auto_renew"]=renew_original.str.strip().str.lower().map({"yes":"Yes","y":"Yes","no":"No","n":"No"});auto_renew_values_changed=int((renew_original.astype(str)!=s.auto_renew.astype(str)).sum())
    s["age"]=age_numeric;s.loc[~s.age.between(10,100),"age"]=np.nan
    r=r.drop_duplicates().copy();orphan_rows_removed=int((~r.subscriber_id.isin(s.subscriber_id)).sum());r=r[r.subscriber_id.isin(s.subscriber_id)].copy()
    status_original=r.status.astype("string").str.strip();status_values_lowercased=int((status_original.astype(str)!=status_original.str.lower().astype(str)).sum())
    prices=s.set_index("subscriber_id").monthly_recharge_inr
    rawamt=r.amount_inr.astype(str).str.strip().str.replace(",","",regex=False).str.replace("₹","",regex=False)
    r["amount_inr"]=pd.to_numeric(rawamt,errors="coerce");bad=r.amount_inr.isna()
    r.loc[bad,"amount_inr"]=r.loc[bad,"subscriber_id"].map(prices)
    r["status"]=status_original.str.lower()
    date_parsed=pd.to_datetime(r.recharge_date,errors="coerce");date_parse_failures=int(date_parsed.isna().sum());r["recharge_date"]=date_parsed.dt.strftime("%Y-%m-%d")
    for name,df in [("subscribers",s),("recharges",r),("plans",p)]:df.to_csv(clean/f"{name}.csv",index=False)
    with sqlite3.connect(ROOT/"data/tataplay.db") as db:
      for name,df in [("subscribers",s),("recharges",r),("plans",p)]:df.to_sql(name,db,index=False,if_exists="replace")
      # The four executable analytical queries are run below with named result tables.
    report["clean_summary"]={"subscriber_rows":len(s),"recharge_rows":len(r),"subscriber_duplicates_removed":subscriber_duplicates_removed,"recharge_duplicates_removed":recharge_duplicates_removed,"orphan_recharge_rows_removed":orphan_rows_removed,"city_values_normalized":city_values_changed,"auto_renew_values_normalized":auto_renew_values_changed,"invalid_nonblank_ages_set_missing":invalid_age_count,"status_values_lowercased":status_values_lowercased,"date_parse_failures":date_parse_failures,"age_missing":int(s.age.isna().sum()),"payment_mode_missing":int(s.payment_mode.isna().sum()),"amounts_rebuilt":int(bad.sum()),"status_counts":r.status.value_counts().to_dict(),"successful_recharge_sum":float(r.loc[r.status.eq("success"),"amount_inr"].sum()),"city_counts":s.city.value_counts().to_dict(),"auto_renew_counts":s.auto_renew.value_counts().to_dict(),"churned":int(s.churned.sum())}
    # Persist SQL results and independently verify Q1 using pandas groupby.
    with sqlite3.connect(ROOT/"data/tataplay.db") as db:
      q1=pd.read_sql_query("SELECT p.plan_name,SUM(r.amount_inr) revenue_inr,AVG(r.amount_inr) avg_recharge_inr,COUNT(DISTINCT s.subscriber_id) subscribers FROM recharges r JOIN subscribers s USING(subscriber_id) JOIN plans p USING(plan_id) WHERE r.status='success' GROUP BY p.plan_name ORDER BY revenue_inr DESC",db)
      q2=pd.read_sql_query("SELECT s.subscriber_id,s.tenure_months FROM subscribers s LEFT JOIN (SELECT DISTINCT subscriber_id FROM recharges WHERE status='success') r USING(subscriber_id) WHERE r.subscriber_id IS NULL",db)
      q3=pd.read_sql_query("WITH totals AS (SELECT s.subscriber_id,s.city,SUM(r.amount_inr) total FROM subscribers s JOIN recharges r USING(subscriber_id) WHERE r.status='success' GROUP BY s.subscriber_id,s.city) SELECT subscriber_id,city,total,RANK() OVER(PARTITION BY city ORDER BY total DESC) rank,DENSE_RANK() OVER(PARTITION BY city ORDER BY total DESC) dense_rank,ROW_NUMBER() OVER(PARTITION BY city ORDER BY total DESC,subscriber_id) row_num FROM totals ORDER BY city,total DESC,subscriber_id",db)
      q4=pd.read_sql_query("SELECT recharge_id,recharge_date,amount_inr,SUM(amount_inr) OVER(ORDER BY recharge_date,recharge_id) running_total FROM recharges WHERE subscriber_id='TP00010' AND status='success' ORDER BY recharge_date,recharge_id",db)
      report["q1"]=q1.to_dict("records");report["q2"]={"count":len(q2),"zero_tenure":int(q2.tenure_months.eq(0).sum())};report["q3_rank1_counts"]=q3[q3["rank"].eq(1)].groupby("city").subscriber_id.count().to_dict();report["q3_kolkata_first4"]=q3[q3.city.eq("Kolkata")].head(4).to_dict("records");report["q4_tp00010"]=q4.to_dict("records")
      group=s.groupby("plan_id").size()
    # Q1 pandas cross-check: successful amount totals grouped by plan and joined plan metadata.
    ps=r[r.status.eq("success")].merge(s[["subscriber_id","plan_id"]],on="subscriber_id").merge(p[["plan_id","plan_name"]],on="plan_id")
    pg=ps.groupby("plan_name").agg(revenue_inr=("amount_inr","sum"),avg_recharge_inr=("amount_inr","mean"),subscribers=("subscriber_id","nunique")).reset_index().sort_values("revenue_inr",ascending=False)
    report["q1_pandas_groupby_matches_sql"]=bool(np.allclose(pg.revenue_inr.to_numpy(),q1.revenue_inr.to_numpy()) and np.allclose(pg.avg_recharge_inr.to_numpy(),q1.avg_recharge_inr.to_numpy()) and pg.plan_name.tolist()==q1.plan_name.tolist())
    q1.to_csv(ROOT/"outputs/part_a_q1.csv",index=False);q3.to_csv(ROOT/"outputs/part_a_q3.csv",index=False);q4.to_csv(ROOT/"outputs/part_a_q4.csv",index=False)
    (ROOT/"outputs/part_a_report.json").write_text(json.dumps(report,indent=2,default=str));print(json.dumps(report,indent=2,default=str))
if __name__=="__main__":run()
