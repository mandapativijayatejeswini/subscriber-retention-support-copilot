"""Reproduce the required offline client/API behavior demonstrations."""
import json
import mock_llm
from llm_client import call_llm,reset_stats,CALL_STATS
def run():
    """Exercise authentication/URL errors, length, chat memory and 30-call rate-limit recovery."""
    payload={"model":"openai/gpt-4o-mini","messages":[{"role":"user","content":"Hello"}],"temperature":0,"max_tokens":300}
    mock_llm.reset();bad_auth=mock_llm.post(mock_llm.URL,headers={"Content-Type":"application/json"},json=payload).status_code
    mock_llm.reset();bad_url=mock_llm.post("https://invalid.example/chat",headers={"Authorization":"Bearer x"},json=payload).status_code
    mock_llm.reset();short=dict(payload);short["max_tokens"]=3;length=mock_llm.post(mock_llm.URL,headers={"Authorization":"Bearer x"},json=short).json()["choices"][0]["finish_reason"]
    mock_llm.reset();reset_stats();alone=call_llm([{"role":"user","content":"What is my name?"}])
    mock_llm.reset();with_context=call_llm([{"role":"user","content":"My name is Asha."},{"role":"assistant","content":"Nice to meet you, Asha."},{"role":"user","content":"What is my name?"}])
    mock_llm.reset();reset_stats()
    for i in range(30):call_llm([{"role":"user","content":f"Simple check {i}"}])
    result={"unauthorized_status":bad_auth,"wrong_url_status":bad_url,"short_finish_reason":length,"no_memory_answer":alone,"same_request_context_answer":with_context,"thirty_logical_calls_posts":CALL_STATS["posts"],"rate_limited_responses_recovered":CALL_STATS["rate_limited"]}
    assert bad_auth==401 and bad_url==404 and length=="length" and CALL_STATS["posts"]==33 and CALL_STATS["rate_limited"]==3
    print(json.dumps(result,indent=2));return result
if __name__=="__main__":run()
