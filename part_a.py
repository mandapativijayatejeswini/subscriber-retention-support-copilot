from pathlib import Path
import sqlite3,pandas as pd
ROOT=Path(__file__).parent
def run():
 raw=ROOT/"data/raw";clean=ROOT/"data/clean";clean.mkdir(parents=True,exist_ok=True)
 s=pd.read_csv(raw/"subscribers.csv");r=pd.read_csv(raw/"recharges.csv");p=pd.read_csv(raw/"plans.csv")
 print("subscriber shape",s.shape,"dups",s.duplicated().sum());print(s.isna().sum())
 print("recharge shape",r.shape,"dups",r.duplicated().sum());print(r.isna().sum())
 s=s.drop_duplicates(); city={"chennai":"Chennai","madras":"Chennai","mumbai":"Mumbai","bombay":"Mumbai","bengaluru":"Bengaluru","bangalore":"Bengaluru","delhi":"Delhi","new delhi":"Delhi","hyderabad":"Hyderabad","hyd":"Hyderabad","pune":"Pune","kolkata":"Kolkata","calcutta":"Kolkata"}
 s["city"]=s.city.astype(str).str.strip().str.lower().map(city)
 s["auto_renew"]=s.auto_renew.astype(str).str.strip().str.lower().map({"yes":"Yes","y":"Yes","true":"Yes","1":"Yes","no":"No","n":"No","false":"No","0":"No"})
 s["age"]=pd.to_numeric(s.age,errors="coerce");s.loc[~s.age.between(10,100),"age"]=pd.NA
 r=r.drop_duplicates();r=r[r.subscriber_id.isin(s.subscriber_id)].copy()
 prices=s.set_index("subscriber_id").monthly_recharge_inr
 r["amount_inr"]=pd.to_numeric(r.amount_inr.astype(str).str.replace(",","",regex=False).str.replace("₹","",regex=False),errors="coerce")
 bad=r.amount_inr.isna();r.loc[bad,"amount_inr"]=r.loc[bad,"subscriber_id"].map(prices)
 r["status"]=r.status.astype(str).str.strip().str.lower();r["recharge_date"]=pd.to_datetime(r.recharge_date,errors="coerce").dt.strftime("%Y-%m-%d")
 for name,df in [("subscribers",s),("recharges",r),("plans",p)]:df.to_csv(clean/f"{name}.csv",index=False)
 with sqlite3.connect(ROOT/"data/tataplay.db") as db:
  for name,df in [("subscribers",s),("recharges",r),("plans",p)]:df.to_sql(name,db,index=False,if_exists="replace")
 print("clean",len(s),len(r),"rebuilt",int(bad.sum()),r.status.value_counts().to_dict())
if __name__=="__main__":run()
