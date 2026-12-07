"""Support-ticket classification/extraction, Chroma policy retrieval, and validated retention briefs."""
from pathlib import Path
import json,re,sqlite3
import pandas as pd
import chromadb
from chromadb.utils import embedding_functions
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from pydantic import BaseModel,Field,ValidationError
from typing import Literal
import mock_llm
from llm_client import call_llm,reset_stats,CALL_STATS
from features import features,NUM,CAT
import joblib,numpy as np
ROOT=Path(__file__).parent;RAW=ROOT/"data/raw";POL=ROOT/"data/policies";OUT=ROOT/"outputs"
FALLBACK="I don't have enough information to answer that."
def chunk_text(text,size=400,overlap=60):
    """Create overlapping character chunks at the brief's exact start/stop rule."""
    step=size-overlap
    return [text[i:i+size] for i in range(0,len(text),step) if i+overlap<len(text)]
def build_chunks(size=400,overlap=60):
    """Read and chunk every policy text, carrying its source filename and chunk index."""
    docs=[]
    for file in sorted(POL.glob("*.txt")):
        for i,txt in enumerate(chunk_text(file.read_text(encoding="utf-8"),size,overlap)):
            docs.append({"id":f"{file.name}::{i}","source":file.name,"chunk":i,"text":txt})
    return docs
def build_collection(size=400,overlap=60):
    """Build a fresh in-memory Chroma collection using all-MiniLM-L6-v2 and cosine distance."""
    client=chromadb.Client()
    collection_name=f"policy_chunks_{size}_{overlap}"
    try:client.delete_collection(collection_name)
    except Exception:pass
    ef=embedding_functions.ONNXMiniLM_L6_V2()
    col=client.create_collection(collection_name,metadata={"hnsw:space":"cosine"},embedding_function=ef)
    docs=build_chunks(size,overlap)
    col.add(ids=[d["id"] for d in docs],documents=[d["text"] for d in docs],metadatas=[{"source":d["source"],"chunk":d["chunk"]} for d in docs])
    return client,col,docs
def retrieve(query,k=3,collection=None):
    """Return ranked source/similarity/text objects; similarity is one minus cosine distance."""
    if collection is None:
        global _COLLECTION
        if _COLLECTION is None:_COLLECTION=build_collection()[1]
        collection=_COLLECTION
    res=collection.query(query_texts=[query],n_results=min(k,collection.count()))
    out=[]
    for doc,meta,dist in zip(res["documents"][0],res["metadatas"][0],res["distances"][0]):
        out.append({"source":meta["source"],"chunk":meta["chunk"],"similarity":float(1-dist),"text":doc})
    return out
def answer(question,collection=None,threshold=.32,k=3):
    """Answer from retrieved context only, with the required exact no-answer fallback."""
    top=retrieve(question,k,collection)
    if not top or top[0]["similarity"]<threshold:return FALLBACK,[]
    context="\n\n".join(f'[{x["source"]}]\n{x["text"]}' for x in top)
    msgs=[{"role":"system","content":"POLICY ASSISTANT. Answer using only the context below. If the context does not contain the answer, say you do not have enough information."},{"role":"user","content":f"CONTEXT:\n{context}\nQUESTION:\n{question}"}]
    return call_llm(msgs),[x["source"] for x in top]
def keyword_baseline(question,policy_files):
    """Pick the policy file with most shared non-stop words; alphabetical tie break."""
    words=set(re.findall(r"[a-z]+",question.lower()))-mock_llm.STOP
    scores=[]
    for f in sorted(policy_files):
        fw=set(re.findall(r"[a-z]+",f.read_text().lower()))-mock_llm.STOP
        scores.append((len(words&fw),f.name))
    return sorted(scores,key=lambda x:(-x[0],x[1]))[0][1]
def make_chain(system_prompt):
    """Create the required LangChain prompt | callable | StrOutputParser chain."""
    prompt=ChatPromptTemplate.from_messages([("system",system_prompt),("human","{ticket}")])
    def invoke(prompt_value):
        """Send serialized prompt messages to the offline client."""
        msgs=[{"role":m.type if m.type!="human" else "user","content":m.content} for m in prompt_value.to_messages()]
        return call_llm(msgs)
    return prompt|invoke|StrOutputParser()
class TicketRecord(BaseModel):
    """Schema for extracted structured ticket fields."""
    subscriber_id:str|None=None
    category:Literal["billing","signal","plan_change","cancellation"]
    urgency:int=Field(ge=1,le=5)
    wants_refund:bool
class RetentionBrief(BaseModel):
    """Schema for the model-generated retention recommendation."""
    subscriber_id:str
    risk_band:Literal["High","Medium","Low"]
    recommended_action:str
    policy_source:str
def classify():
    """Run weak, strong zero-shot and 13-example few-shot prompts over the 146 readable tickets."""
    tickets=pd.read_csv(RAW/"tickets.csv");tickets=tickets[tickets.text.astype(str).str.strip().ne("...")].copy()
    examples=pd.read_csv(RAW/"few_shot_examples.csv")
    strong=("TICKET CLASSIFIER. You are a support ticket classifier. Choose exactly one label from billing, signal, plan_change, cancellation. Respond with only the label. Do not invent new labels.")
    few=strong+"\nExamples:\n"+"\n".join(f"Ticket: {r.text}\nLabel: {r.label}" for _,r in examples.iterrows())
    prompts={"weak":"TICKET CLASSIFIER. Classify the ticket.","strong_zero_shot":strong,"few_shot":few}
    results={}
    for name,system in prompts.items():
        mock_llm.reset();reset_stats();chain=make_chain(system);pred=[]
        for _,row in tickets.iterrows():
            try:pred.append(chain.invoke({"ticket":row.text}))
            except Exception:pred.append("ERROR")
        valid=sum(p in mock_llm.LABELS for p in pred);acc=sum(p==t for p,t in zip(pred,tickets.true_category))/len(tickets)
        results[name]={"valid_outputs":valid,"accuracy":acc,"rate_limited_recovered":CALL_STATS["rate_limited"],"post_calls":CALL_STATS["posts"]}
        if name=="few_shot":
            pd.DataFrame({"ticket_id":tickets.ticket_id,"prediction":pred,"true_category":tickets.true_category}).to_csv(OUT/"ticket_classification.csv",index=False)
    return results
def extract_tickets():
    """Validate ticket JSON; retry malformed/schema-invalid outputs twice and isolate manual-review rows."""
    tickets=pd.read_csv(RAW/"tickets.csv");mock_llm.reset();reset_stats();rows=[];first_fail={"invalid_json":0,"schema":0}
    sys="TICKET EXTRACTOR. Extract subscriber_id, category, urgency (1-5), wants_refund. Return one JSON object only."
    for _,t in tickets.iterrows():
        msgs=[{"role":"system","content":sys},{"role":"user","content":str(t.text)}];record=None;attempts=0;first_kind=None;badreply=""
        for retry in range(3):
            attempts+=1;raw=""
            try:
                raw=call_llm(msgs);record=TicketRecord.model_validate_json(raw);break
            except Exception as e:
                if first_kind is None:first_kind="invalid_json" if "json" in str(e).lower() or "extra" in str(e).lower() else "schema"
                badreply=raw
                msgs.extend([{"role":"assistant","content":badreply},{"role":"user","content":"VALIDATION ERROR: "+str(e)}])
        if first_kind:first_fail[first_kind]+=1
        rows.append({"ticket_id":t.ticket_id,"status":"valid" if record else "manual_review","attempts":attempts,"record":record.model_dump() if record else None})
    with open(OUT/"ticket_extractions.jsonl","w",encoding="utf-8") as f:
        for row in rows:f.write(json.dumps(row)+"\n")
    valid=[x["record"] for x in rows if x["record"]]
    return {"statuses":pd.Series([x["status"] for x in rows]).value_counts().to_dict(),"attempts":pd.Series([x["attempts"] for x in rows]).value_counts().to_dict(),"first_attempt_failure_types":first_fail,"valid_count":len(valid),"wants_refund_true":sum(x["wants_refund"] for x in valid),"null_subscriber_id":sum(x["subscriber_id"] is None for x in valid),"rate_limited_recovered":CALL_STATS["rate_limited"]}
def evaluate_rag(collection,docs):
    """Evaluate semantic retrieval, grounded and ungrounded mock answers, and keyword baseline."""
    ev=pd.read_csv(RAW/"policy_eval.csv");files=sorted(POL.glob("*.txt"));rows=[];answerable=ev[ev.expected_file.fillna("").astype(str).ne("")]
    for _,q in ev.iterrows():
        top=retrieve(q.question,3,collection);a,_=answer(q.question,collection,threshold=.32)
        unground=call_llm([{"role":"system","content":"POLICY ASSISTANT. Answer the question."},{"role":"user","content":q.question}])
        rows.append({"question":q.question,"expected_file":q.expected_file,"top1_source":top[0]["source"] if top else "","top1_similarity":top[0]["similarity"] if top else -1,"hit_at_3":int(q.expected_file in [x["source"] for x in top]),"grounded_answer":a,"ungrounded_answer":unground})
    pd.DataFrame(rows).to_csv(OUT/"rag_eval.csv",index=False)
    rdf=pd.DataFrame(rows);ans=rdf[rdf.expected_file.fillna("").astype(str).ne("")]
    return {"chunk_count":len(docs),"top3_hits":int(ans.hit_at_3.sum()),"top1_hits":int(ans.top1_source.eq(ans.expected_file).sum()),"answerable_top1_similarity_min":float(ans.top1_similarity.min()),"answerable_top1_similarity_max":float(ans.top1_similarity.max()),"answerable_top1_similarity_mean":float(ans.top1_similarity.mean()),"unanswerable_top1_similarities":rdf[rdf.expected_file.fillna("").astype(str).eq("")].top1_similarity.tolist(),"keyword_baseline_correct":int(sum(keyword_baseline(q.question,files)==q.expected_file for _,q in answerable.iterrows())),"grounded_expected_fact_count":int(sum(str(q.expected_fact).lower() in str(a).lower() for q,a in zip(ev.itertuples(),rdf.grounded_answer))),"unanswerable_fallback_count":int(sum(a==FALLBACK for a in rdf.loc[rdf.expected_file.fillna("").astype(str).eq(""),"grounded_answer"])),"ungrounded_unique_answers":int(rdf.ungrounded_answer.nunique())}
def build_brief(subscriber_id,priority_row=None,segments=None,model=None,collection=None):
    """Fetch feature values through SQLite, assert probability reproducibility and validate one generated brief."""
    db=sqlite3.connect(ROOT/"data/tataplay.db")
    row=pd.read_sql_query("SELECT * FROM subscribers WHERE subscriber_id=?",db,params=[subscriber_id])
    assert len(row)==1
    agg=pd.read_sql_query("SELECT COALESCE(SUM(CASE WHEN lower(status)='success' THEN 1 ELSE 0 END),0) n_success_6m,COALESCE(SUM(CASE WHEN lower(status)='failed' THEN 1 ELSE 0 END),0) n_failed_6m,MAX(CASE WHEN lower(status)='success' THEN recharge_date END) last_success FROM recharges WHERE subscriber_id=? AND recharge_date<='2026-03-31' AND recharge_date>='2025-10-01'",db,params=[subscriber_id]).iloc[0]
    subs=pd.read_sql_query("SELECT * FROM subscribers",db);rech=pd.read_sql_query("SELECT * FROM recharges",db);db.close()
    d=features(subs,rech);feat=d[d.subscriber_id.eq(subscriber_id)].copy();feat=feat.replace({None:np.nan})
    probability=float(model.predict_proba(feat[NUM+CAT])[0,1]);given=float(priority_row.churn_probability)
    assert round(probability,4)==round(given,4),f"Saved pipeline probability mismatch {subscriber_id}: {probability} != {given}"
    band="High" if given>=.4 else "Medium" if given>=.2 else "Low";tenure=int(row.iloc[0].tenure_months);failed=int(agg.n_failed_6m or 0);segment=segments.loc[subscriber_id,"segment_name"]
    expected_action="Offer an auto-renew setup call and a 7 day grace extension." if band=="High" and failed>=3 else "Offer a loyalty discount of 15 percent on the next three recharges." if band=="High" and tenure>=12 else "Offer a free add-on pack for 2 months." if band=="High" else "No retention offer applies; keep monitoring the account."
    query=f"retention offer for a {band} risk subscriber with {tenure} months tenure and {failed} failed recharges"
    top=retrieve(query,3,collection);ctx="\n\n".join(f'[{c["source"]}]\n{c["text"]}' for c in top)
    user=f"FACTS:\nsubscriber_id: {subscriber_id}\nrisk_band: {band}\ntenure_months: {tenure}\nfailed_recharges_6m: {failed}\nsegment: {segment}\n\nPOLICY CONTEXT:\n{ctx}"
    msgs=[{"role":"system","content":"RETENTION BRIEF. Reply with one JSON object only. Use only the policy context to select the offer and cite the actual policy file as policy_source."},{"role":"user","content":user}]
    brief=None;err=""
    for attempt in range(3):
        try:
            raw=call_llm(msgs);brief=RetentionBrief.model_validate_json(raw);assert brief.subscriber_id==subscriber_id and brief.risk_band==band and (POL/brief.policy_source).is_file() and brief.policy_source=="retention_offers_policy.txt" and brief.recommended_action==expected_action;break
        except Exception as e:
            bad=raw if "raw" in locals() else ""
            msgs.extend([{"role":"assistant","content":bad},{"role":"user","content":"VALIDATION ERROR: "+str(e)}]);err=str(e)
    if brief is None:raise ValueError(f"Could not validate retention brief {subscriber_id}: {err}")
    return {"subscriber_id":subscriber_id,"risk_band":band,"tenure_months":tenure,"failed_recharges_6m":failed,"segment":segment,"brief":brief.model_dump()}
_COLLECTION=None
def run():
    """Run all Part D stages and write the four mandated machine-readable outputs plus reports."""
    OUT.mkdir(exist_ok=True)
    classification=classify();extraction=extract_tickets()
    global _COLLECTION
    client,col,docs=build_collection(400,60);_COLLECTION=col
    mock_llm.reset();reset_stats();rag=evaluate_rag(col,docs)
    # Chunk-size ablation (answerable reference questions only).
    small_client,small_col,small_docs=build_collection(200,30);ev=pd.read_csv(RAW/"policy_eval.csv");answerable=ev[ev.expected_file.fillna("").astype(str).ne("")]
    small_hits=0;small_facts=0
    for _,q in answerable.iterrows():
        top=retrieve(q.question,3,small_col);small_hits+=int(any(q.expected_fact.lower() in c["text"].lower() for c in top));a,_=answer(q.question,small_col,.32);small_facts+=int(q.expected_fact.lower() in a.lower())
    # Model-produced briefs for top 15 priority candidates.
    mock_llm.reset();reset_stats()
    priority=pd.read_csv(OUT/"retention_priority.csv").head(15);segments=pd.read_csv(OUT/"segments.csv").set_index("subscriber_id");model=joblib.load(OUT/"churn_model.joblib")
    briefs=[build_brief(r.subscriber_id,r,segments,model,col) for _,r in priority.iterrows()]
    with open(OUT/"retention_briefs.jsonl","w",encoding="utf-8") as f:
        for b in briefs:f.write(json.dumps(b)+"\n")
    report={"classification":classification,"extraction":extraction,"rag":rag,"chunk_ablation":{"chunks_200_30":len(small_docs),"facts_in_top3":small_hits,"grounded_answers_contain_fact":small_facts},"briefs":{"valid":len(briefs),"risk_bands":pd.Series([b["risk_band"] for b in briefs]).value_counts().to_dict(),"actions":pd.Series([b["brief"]["recommended_action"] for b in briefs]).value_counts().to_dict()}}
    (OUT/"part_d_report.json").write_text(json.dumps(report,indent=2,default=str));print(json.dumps(report,indent=2,default=str))
if __name__=="__main__":run()
