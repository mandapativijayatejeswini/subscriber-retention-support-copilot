from pathlib import Path
import json,re,pandas as pd
from pydantic import BaseModel,Field
from typing import Literal
from llm_client import call_llm
ROOT=Path(__file__).parent;POL=ROOT/"data/policies";OUT=ROOT/"outputs"
FALLBACK="I don't have enough information to answer that."
def chunk_text(text,size=400,overlap=60):
 return [text[i:i+size] for i in range(0,len(text),size-overlap) if i+overlap<len(text)]
def chunks(size=400,overlap=60):
 return [{"source":f.name,"chunk":i,"text":t} for f in sorted(POL.glob("*.txt")) for i,t in enumerate(chunk_text(f.read_text(),size,overlap))]
def retrieve(q,k=3):
 terms=set(re.findall(r"[a-z]+",q.lower()));sc=[]
 for d in chunks():
  words=set(re.findall(r"[a-z]+",d["text"].lower()));score=len(terms&words)/max(1,len(terms|words));sc.append((score,d))
 sc.sort(key=lambda x:x[0],reverse=True);return [{"source":d["source"],"similarity":float(v),"text":d["text"]} for v,d in sc[:k]]
def answer(q):
 top=retrieve(q)
 if not top or top[0]["similarity"]<.10:return FALLBACK,[]
 ctx="\n\n".join(f'[{x["source"]}]\n{x["text"]}' for x in top)
 a=call_llm([{"role":"system","content":"POLICY ASSISTANT. Answer using only the context below and say you do not have enough information otherwise."},{"role":"user","content":f"CONTEXT:\n{ctx}\nQUESTION:\n{q}"}]);return a,[x["source"] for x in top]
class TicketRecord(BaseModel):
 subscriber_id:str|None=None
 category:Literal["billing","signal","plan_change","cancellation"]
 urgency:int=Field(ge=1,le=5)
 wants_refund:bool
class RetentionBrief(BaseModel):
 subscriber_id:str;risk_band:Literal["High","Medium","Low"];recommended_action:str;policy_source:str
def run():
 OUT.mkdir(exist_ok=True);tickets=pd.read_csv(ROOT/"data/raw/tickets.csv");cls=[]
 for _,t in tickets.iterrows():
  try:v=call_llm([{"role":"system","content":"TICKET CLASSIFIER. Return only the label."},{"role":"user","content":str(t.text)}]);status="ok"
  except Exception:v="manual_review";status="error"
  cls.append({"ticket_id":t.ticket_id,"prediction":v,"status":status,"expected":t.true_category})
 pd.DataFrame(cls).to_csv(OUT/"ticket_classification.csv",index=False)
 extracts=[]
 for _,t in tickets.iterrows():
  messages=[{"role":"system","content":"TICKET EXTRACTOR. Return JSON with subscriber_id, category, urgency, wants_refund."},{"role":"user","content":str(t.text)}];rec=None;attempt=0
  while attempt<3:
   attempt+=1
   try:rec=TicketRecord.model_validate_json(call_llm(messages));break
   except Exception as e:messages.extend([{"role":"assistant","content":"{}"},{"role":"user","content":"VALIDATION ERROR: "+str(e)}])
  extracts.append({"ticket_id":t.ticket_id,"status":"valid" if rec else "manual_review","attempts":attempt,"record":rec.model_dump() if rec else None})
 with open(OUT/"ticket_extractions.jsonl","w") as f:
  for x in extracts:f.write(json.dumps(x)+"\n")
 ev=pd.read_csv(ROOT/"data/raw/policy_eval.csv");rr=[]
 for _,q in ev.iterrows():
  a,_=answer(q.question);top=retrieve(q.question);rr.append({"question":q.question,"expected_file":q.expected_file,"top1_source":top[0]["source"],"top1_similarity":top[0]["similarity"],"hit_at_3":int(q.expected_file in [x["source"] for x in top]),"grounded_answer":a,"ungrounded_answer":"A confident but ungrounded answer."})
 pd.DataFrame(rr).to_csv(OUT/"rag_eval.csv",index=False)
 subs=pd.read_csv(ROOT/"data/clean/subscribers.csv");rech=pd.read_csv(ROOT/"data/clean/recharges.csv");seg=pd.read_csv(OUT/"segments.csv").set_index("subscriber_id").segment;priority=pd.read_csv(OUT/"retention_priority.csv").head(15)
 with open(OUT/"retention_briefs.jsonl","w") as f:
  for _,p in priority.iterrows():
   sid=p.subscriber_id;row=subs[subs.subscriber_id==sid].iloc[0];tenure=int(row.tenure_months);failed=int(((rech.subscriber_id==sid)&(rech.status=="failed")).sum());band="High" if p.churn_probability>=.4 else "Medium" if p.churn_probability>=.2 else "Low"
   action="Auto-renew setup call and grace extension" if band=="High" and failed>=3 else "15% loyalty discount" if band=="High" and tenure>=12 else "Free add-on pack for 2 months" if band=="High" else "No offer"
   b=RetentionBrief(subscriber_id=sid,risk_band=band,recommended_action=action,policy_source="retention_offers_policy.txt")
   f.write(json.dumps({"subscriber_id":sid,"risk_band":band,"tenure_months":tenure,"failed_recharges_6m":failed,"segment":seg[sid],"brief":b.model_dump()})+"\n")
if __name__=="__main__":run()
