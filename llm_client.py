"""Configured offline mock/live chat client with bounded exponential retry for HTTP 429."""
import os,time,warnings
import mock_llm
BASE_DELAY=.05
CALL_STATS={"posts":0,"rate_limited":0,"retries":0}
def reset_stats():
    """Reset local request counters; call alongside mock_llm.reset for an independent demonstration."""
    CALL_STATS.update(posts=0,rate_limited=0,retries=0)
def call_llm(messages,temperature=0.0,max_tokens=300):
    """Call the deterministic mock by default or configured live endpoint; retry only 429 up to 3 times."""
    payload={"model":"openai/gpt-4o-mini","messages":messages,"temperature":temperature,"max_tokens":max_tokens}
    live=os.getenv("LLM_MODE","mock").lower()=="live"
    if live:
        import requests
        url=os.getenv("LLM_URL","https://openrouter.ai/api/v1/chat/completions")
        key=os.getenv("OPENROUTER_API_KEY")
        if not key:raise RuntimeError("LLM_MODE=live requires OPENROUTER_API_KEY in environment")
        post=lambda:requests.post(url,headers={"Authorization":f"Bearer {key}","Content-Type":"application/json"},json=payload,timeout=60)
    else:
        url=mock_llm.URL
        post=lambda:mock_llm.post(url,headers={"Authorization":"Bearer offline","Content-Type":"application/json"},json=payload)
    for retry in range(4):
        response=post();CALL_STATS["posts"]+=1
        if response.status_code==429:
            CALL_STATS["rate_limited"]+=1
            if retry==3:raise RuntimeError("HTTP 429: rate limit persisted after three retries")
            CALL_STATS["retries"]+=1;time.sleep(BASE_DELAY*(2**retry));continue
        if response.status_code!=200:
            raise RuntimeError(f"Chat request failed with HTTP {response.status_code}: {getattr(response,'text','')}")
        body=response.json();choice=body["choices"][0]
        if choice.get("finish_reason")=="length":warnings.warn("Mock/model response stopped because finish_reason=length; consider increasing max_tokens.",RuntimeWarning)
        return choice["message"]["content"]
    raise RuntimeError("Unexpected retry exhaustion")
