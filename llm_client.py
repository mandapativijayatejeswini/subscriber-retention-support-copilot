import mock_llm
URL="https://openrouter.ai/api/v1/chat/completions"
def call_llm(messages,model="mock-model",max_retries=3):
 for _ in range(max_retries):
  r=mock_llm.post(URL,headers={"Authorization":"Bearer offline","Content-Type":"application/json"},json={"model":model,"messages":messages})
  if r.status_code==429:continue
  if r.status_code in (401,404):raise RuntimeError(f"endpoint {r.status_code}")
  if r.status_code!=200:raise RuntimeError(f"request {r.status_code}")
  c=r.json()["choices"][0]
  if c.get("finish_reason")=="length":messages=messages+[{"role":"assistant","content":c["message"]["content"]},{"role":"user","content":"Continue with a complete response."}];continue
  return c["message"]["content"]
 raise RuntimeError("retry limit reached")
