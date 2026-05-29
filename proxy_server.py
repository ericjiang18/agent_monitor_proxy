"""Self-contained OpenAI-compatible proxy + browser dashboard. No litellm.

- POST /v1/chat/completions  -> forwards to OpenAI, times it, computes cost, logs.
- GET  /                     -> HTML dashboard (auto-refreshing).
- GET  /api/calls            -> JSON feed the dashboard reads.

Run:
    OPENAI_API_KEY=... python proxy_server.py            # listens on :4000
Point your agent at it:
    ChatOpenAI(base_url="http://localhost:4000/v1", api_key="anything")
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

UPSTREAM = os.environ.get("OPENAI_UPSTREAM", "https://api.openai.com/v1")
OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
LOG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calls.jsonl")

# USD per 1M tokens. Extend as needed.
PRICING = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
}


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    key = next((k for k in PRICING if model.startswith(k)), None)
    if key is None:
        return 0.0
    pin, pout = PRICING[key]
    return prompt_tokens / 1_000_000 * pin + completion_tokens / 1_000_000 * pout


app = FastAPI(title="DIY LLM Proxy")


def _log(row: dict) -> None:
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()
    model = body.get("model", "unknown")
    messages = body.get("messages", [])
    is_stream = bool(body.get("stream"))

    # Grouping: the agent passes these so we can reconstruct "1 query = N calls".
    trace_id = request.headers.get("x-trace-id") or "untraced"
    trace_name = request.headers.get("x-trace-name") or ""
    tools = body.get("tools") or []
    tool_names = [t.get("function", {}).get("name") for t in tools if isinstance(t, dict)]

    last_user = next(
        (str(m.get("content"))[:400] for m in reversed(messages)
         if isinstance(m, dict) and m.get("role") == "user"),
        None,
    )

    headers = {"Authorization": f"Bearer {OPENAI_API_KEY}", "Content-Type": "application/json"}
    t0 = time.perf_counter()

    # Streaming pass-through (we still log token usage if the client requests it).
    if is_stream:
        async def gen():
            async with httpx.AsyncClient(timeout=120) as client:
                async with client.stream("POST", f"{UPSTREAM}/chat/completions",
                                         json=body, headers=headers) as r:
                    async for chunk in r.aiter_bytes():
                        yield chunk
            _log({
                "ts": datetime.now(timezone.utc).isoformat(), "status": "success",
                "trace_id": trace_id, "trace_name": trace_name,
                "model": model, "latency_s": round(time.perf_counter() - t0, 3),
                "cost_usd": None, "usage": {}, "n_messages": len(messages),
                "last_user_msg": last_user, "completion_head": "(streamed)", "stream": True,
                "request_messages": messages, "tools_available": tool_names,
                "response_message": None, "finish_reason": "stop",
            })
        return StreamingResponse(gen(), media_type="text/event-stream")

    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(f"{UPSTREAM}/chat/completions", json=body, headers=headers)
    latency = round(time.perf_counter() - t0, 3)
    data = resp.json()

    status = "success" if resp.status_code == 200 else "failure"
    usage = data.get("usage", {}) if isinstance(data, dict) else {}
    pt, ct = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
    cost = estimate_cost(model, pt, ct) if status == "success" else None

    completion_head = None
    response_message = None
    finish_reason = None
    try:
        choice = data["choices"][0]
        finish_reason = choice.get("finish_reason")
        msg = choice["message"]
        response_message = msg
        completion_head = (msg.get("content") or "")[:400] or None
        if not completion_head and msg.get("tool_calls"):
            names = [tc["function"]["name"] for tc in msg["tool_calls"]]
            completion_head = "tool_call -> " + ", ".join(names)
    except Exception:  # noqa: BLE001
        if status == "failure":
            completion_head = str(data)[:400]

    _log({
        "ts": datetime.now(timezone.utc).isoformat(), "status": status,
        "trace_id": trace_id, "trace_name": trace_name,
        "model": model, "latency_s": latency, "cost_usd": cost,
        "usage": {"prompt_tokens": pt, "completion_tokens": ct,
                  "total_tokens": usage.get("total_tokens", pt + ct)},
        "n_messages": len(messages), "last_user_msg": last_user,
        "completion_head": completion_head, "stream": False,
        "request_messages": messages, "tools_available": tool_names,
        "response_message": response_message, "finish_reason": finish_reason,
    })
    return JSONResponse(data, status_code=resp.status_code)


@app.get("/api/calls")
def api_calls():
    rows = []
    if os.path.exists(LOG_PATH):
        with open(LOG_PATH, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    rows.reverse()  # newest first
    n = len(rows)
    tot_cost = sum(r.get("cost_usd") or 0 for r in rows)
    tot_tok = sum((r.get("usage") or {}).get("total_tokens") or 0 for r in rows)
    lats = [r["latency_s"] for r in rows if r.get("latency_s") is not None]
    avg_lat = sum(lats) / len(lats) if lats else 0
    n_traces = len({r.get("trace_id") or "untraced" for r in rows})
    return {"summary": {"calls": n, "traces": n_traces,
                        "total_cost_usd": round(tot_cost, 6),
                        "total_tokens": tot_tok, "avg_latency_s": round(avg_lat, 3)},
            "rows": rows}


DASHBOARD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>LLM Proxy Dashboard</title>
<style>
  :root{--bg:#0d1117;--card:#161b22;--card2:#1c2230;--border:#30363d;--fg:#e6edf3;--muted:#8b949e;--accent:#58a6ff;--ok:#3fb950;--bad:#f85149;--purple:#bc8cff;--amber:#e3b341;}
  *{box-sizing:border-box;}
  body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,Helvetica,Arial;}
  header{padding:18px 24px;border-bottom:1px solid var(--border);display:flex;align-items:center;gap:16px;}
  header h1{font-size:18px;margin:0;font-weight:650;}
  header .dot{width:9px;height:9px;border-radius:50%;background:var(--ok);box-shadow:0 0 8px var(--ok);}
  .cards{display:flex;gap:14px;padding:20px 24px 6px;flex-wrap:wrap;}
  .card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px 18px;min-width:150px;}
  .card .k{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.04em;}
  .card .v{font-size:24px;font-weight:650;margin-top:4px;}
  #traces{padding:14px 24px 40px;}
  .trace{background:var(--card);border:1px solid var(--border);border-radius:10px;margin-bottom:14px;overflow:hidden;}
  .trace>summary{list-style:none;cursor:pointer;padding:14px 18px;display:flex;align-items:center;gap:12px;}
  .trace>summary::-webkit-details-marker{display:none;}
  .trace>summary:hover{background:var(--card2);}
  .chev{transition:transform .15s;color:var(--muted);}
  details[open]>summary .chev{transform:rotate(90deg);}
  .tname{font-weight:650;color:var(--purple);font-family:ui-monospace,Menlo,monospace;font-size:13px;}
  .tq{color:var(--fg);flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
  .badges{display:flex;gap:8px;flex-shrink:0;}
  .badge{background:var(--card2);border:1px solid var(--border);border-radius:6px;padding:2px 9px;font-size:12px;font-variant-numeric:tabular-nums;color:var(--muted);}
  .badge b{color:var(--fg);font-weight:600;}
  .calls{border-top:1px solid var(--border);}
  .call{display:flex;align-items:center;gap:12px;padding:10px 18px 10px 40px;border-bottom:1px solid var(--border);cursor:pointer;}
  .call:last-child{border-bottom:none;}
  .call:hover{background:var(--card2);}
  .round{width:22px;height:22px;border-radius:50%;background:var(--accent);color:#0d1117;font-weight:700;font-size:12px;display:flex;align-items:center;justify-content:center;flex-shrink:0;}
  .call .head{flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
  .call .head.toolcall{color:var(--amber);font-family:ui-monospace,Menlo,monospace;font-size:13px;}
  .mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;color:var(--muted);}
  .pill{padding:1px 8px;border-radius:999px;font-size:11px;font-weight:600;flex-shrink:0;}
  .pill.success{background:rgba(63,185,80,.15);color:var(--ok);}
  .pill.failure{background:rgba(248,81,73,.15);color:var(--bad);}
  .pill.stop{background:rgba(88,166,255,.15);color:var(--accent);}
  .pill.tool_calls{background:rgba(227,179,65,.15);color:var(--amber);}
  /* drawer */
  #ov{position:fixed;inset:0;background:rgba(0,0,0,.6);display:none;z-index:10;}
  #drawer{position:fixed;top:0;right:0;height:100%;width:min(680px,92vw);background:var(--bg);border-left:1px solid var(--border);transform:translateX(100%);transition:transform .2s;z-index:11;display:flex;flex-direction:column;}
  #drawer.open{transform:none;}
  #drawer header{justify-content:space-between;}
  #drawer .body{overflow:auto;padding:16px 20px;}
  .close{cursor:pointer;color:var(--muted);font-size:22px;line-height:1;border:none;background:none;}
  .meta{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:14px;}
  .turn{border:1px solid var(--border);border-radius:8px;margin-bottom:10px;overflow:hidden;}
  .turn .role{padding:5px 12px;font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.05em;}
  .turn .content{padding:10px 12px;white-space:pre-wrap;word-break:break-word;font-size:13px;border-top:1px solid var(--border);}
  .role.system{background:rgba(188,140,255,.12);color:var(--purple);}
  .role.user{background:rgba(88,166,255,.12);color:var(--accent);}
  .role.assistant{background:rgba(63,185,80,.12);color:var(--ok);}
  .role.tool{background:rgba(227,179,65,.12);color:var(--amber);}
  .tc{background:var(--card2);border:1px dashed var(--amber);border-radius:6px;padding:8px 10px;margin:6px 12px;font-family:ui-monospace,Menlo,monospace;font-size:12px;color:var(--amber);}
  .sec{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.05em;margin:18px 0 8px;font-weight:700;}
  footer{color:var(--muted);padding:0 24px 24px;font-size:12px;}
</style></head>
<body>
  <header><span class="dot"></span><h1>DIY LLM Proxy &mdash; live dashboard</h1>
    <span id="updated" style="color:var(--muted);font-size:12px;"></span></header>
  <div class="cards" id="cards"></div>
  <div id="traces"></div>
  <footer>Auto-refreshing every 2s &middot; grouped by trace &middot; click any call to inspect prompt / tool calls / response &middot; no litellm involved</footer>

  <div id="ov" onclick="closeDrawer()"></div>
  <aside id="drawer">
    <header><h1 id="dtitle">Call detail</h1><button class="close" onclick="closeDrawer()">&times;</button></header>
    <div class="body" id="dbody"></div>
  </aside>

<script>
let DATA = {rows:[]};
function esc(s){return (s==null?'':String(s)).replace(/&/g,'&amp;').replace(/</g,'&lt;');}
function fmtTime(s){try{return new Date(s).toLocaleTimeString();}catch(e){return s;}}

function groupTraces(rows){
  // rows are newest-first; group by trace_id, keep call order ascending within trace
  const map = new Map();
  for(const r of rows){
    const k = r.trace_id || 'untraced';
    if(!map.has(k)) map.set(k, []);
    map.get(k).push(r);
  }
  const traces = [];
  for(const [tid, calls] of map){
    calls.sort((a,b)=> new Date(a.ts)-new Date(b.ts));
    const q = calls.find(c=>c.last_user_msg)?.last_user_msg || '';
    const name = calls.find(c=>c.trace_name)?.trace_name || tid;
    const cost = calls.reduce((s,c)=>s+(c.cost_usd||0),0);
    const tok = calls.reduce((s,c)=>s+((c.usage||{}).total_tokens||0),0);
    const lat = calls.reduce((s,c)=>s+(c.latency_s||0),0);
    const last = Math.max(...calls.map(c=>new Date(c.ts).getTime()));
    traces.push({tid,name,q,calls,cost,tok,lat,last});
  }
  traces.sort((a,b)=> b.last-a.last); // newest trace first
  return traces;
}

function renderTurn(m){
  const role = m.role||'?';
  let extra = '';
  if(role==='assistant' && m.tool_calls){
    extra = m.tool_calls.map(tc=>{
      const fn = tc.function||{};
      return `<div class="tc">&#9881; call ${esc(fn.name)}(${esc(fn.arguments)})</div>`;
    }).join('');
  }
  const content = m.content ? `<div class="content">${esc(m.content)}</div>` : '';
  let label = role;
  if(role==='tool') label = 'tool result'+(m.name?(' &middot; '+esc(m.name)):'');
  return `<div class="turn"><div class="role ${role}">${label}</div>${content}${extra}</div>`;
}

function openCall(traceIdx, callIdx){
  const t = DATA._traces[traceIdx]; const c = t.calls[callIdx];
  document.getElementById('dtitle').textContent = `${t.name} \u2014 call ${callIdx+1}/${t.calls.length}`;
  const u = c.usage||{};
  const meta = [
    ['model', c.model],
    ['latency', (c.latency_s==null?'-':c.latency_s.toFixed(2)+'s')],
    ['tokens', `${u.prompt_tokens||0} in / ${u.completion_tokens||0} out`],
    ['cost', c.cost_usd==null?'-':'$'+Number(c.cost_usd).toFixed(6)],
    ['finish', c.finish_reason||'-'],
  ].map(([k,v])=>`<span class="badge">${k} <b>${esc(v)}</b></span>`).join('');

  const tools = (c.tools_available||[]).length
    ? `<div class="sec">tools available to the model</div><div class="mono">${(c.tools_available||[]).map(esc).join(', ')}</div>` : '';

  const reqMsgs = (c.request_messages||[]).map(renderTurn).join('');
  const respHtml = c.response_message ? renderTurn(Object.assign({role:'assistant'}, c.response_message)) : '<div class="mono">(no response captured)</div>';

  document.getElementById('dbody').innerHTML =
    `<div class="meta">${meta}</div>${tools}
     <div class="sec">prompt sent to model (${(c.request_messages||[]).length} messages)</div>${reqMsgs}
     <div class="sec">model response</div>${respHtml}`;
  document.getElementById('ov').style.display='block';
  document.getElementById('drawer').classList.add('open');
}
function closeDrawer(){
  document.getElementById('ov').style.display='none';
  document.getElementById('drawer').classList.remove('open');
}
document.addEventListener('keydown',e=>{if(e.key==='Escape')closeDrawer();});

async function tick(){
  const r = await fetch('/api/calls'); const d = await r.json(); DATA = d;
  const s = d.summary;
  document.getElementById('cards').innerHTML = [
    ['Queries (traces)', d.summary.traces],
    ['LLM calls', s.calls],
    ['Total tokens', s.total_tokens.toLocaleString()],
    ['Total cost', '$'+s.total_cost_usd.toFixed(6)],
    ['Avg latency', s.avg_latency_s.toFixed(2)+'s'],
  ].map(([k,v])=>`<div class="card"><div class="k">${k}</div><div class="v">${v}</div></div>`).join('');

  const traces = groupTraces(d.rows); DATA._traces = traces;
  const openIds = new Set([...document.querySelectorAll('details.trace[open]')].map(e=>e.dataset.tid));
  document.getElementById('traces').innerHTML = traces.map((t,ti)=>{
    const calls = t.calls.map((c,ci)=>{
      const isTool = (c.finish_reason==='tool_calls') || /^tool_call/.test(c.completion_head||'');
      const u=c.usage||{};
      return `<div class="call" onclick="openCall(${ti},${ci})">
        <span class="round">${ci+1}</span>
        <span class="pill ${c.finish_reason==='tool_calls'?'tool_calls':'stop'}">${esc(c.finish_reason||'?')}</span>
        <span class="head ${isTool?'toolcall':''}">${esc(c.completion_head||'')}</span>
        <span class="mono">${(u.prompt_tokens||0)}/${(u.completion_tokens||0)} tok</span>
        <span class="mono">${c.latency_s==null?'':c.latency_s.toFixed(2)+'s'}</span>
      </div>`;
    }).join('');
    const open = openIds.has(t.tid) ? ' open' : '';
    return `<details class="trace" data-tid="${esc(t.tid)}"${open}>
      <summary>
        <span class="chev">&#9656;</span>
        <span class="tname">${esc(t.name)}</span>
        <span class="tq">${esc(t.q)}</span>
        <span class="badges">
          <span class="badge"><b>${t.calls.length}</b> calls</span>
          <span class="badge"><b>${t.tok}</b> tok</span>
          <span class="badge">$<b>${t.cost.toFixed(6)}</b></span>
          <span class="badge"><b>${t.lat.toFixed(2)}</b>s</span>
        </span>
      </summary>
      <div class="calls">${calls}</div>
    </details>`;
  }).join('');
  document.getElementById('updated').textContent = 'updated '+new Date().toLocaleTimeString();
}
tick(); setInterval(tick, 2000);
</script>
</body></html>"""


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return DASHBOARD


@app.get("/health")
def health():
    return {"ok": True}


if __name__ == "__main__":
    port = int(os.environ.get("PROXY_PORT", "4000"))
    print(f"DIY proxy on http://localhost:{port}  (dashboard at /, OpenAI API at /v1)")
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")
