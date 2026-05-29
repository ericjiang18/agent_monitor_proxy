"""Minimal tool-calling agent using ONLY the openai SDK (no langgraph, no langfuse).

Its sole purpose is to generate realistic multi-round traffic so the proxy
dashboard has something to show. Point it at the proxy via base_url and it sends
an `x-trace-id` header per query so the dashboard can group "1 query = N calls".

Run (proxy must be running on :4000):
    python example_agent.py                    # 3 demo queries
    python example_agent.py "your question"    # single ad-hoc query
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
import uuid

from openai import OpenAI

BASE_URL = os.environ.get("LLM_PROXY_BASE_URL", "http://localhost:4000/v1")
API_KEY = os.environ.get("LLM_PROXY_API_KEY", "anything")
MODEL = os.environ.get("DEMO_MODEL", "gpt-4o-mini")

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)


# --- local tool implementations -------------------------------------------------
def calculator(expression: str) -> str:
    allowed = set("0123456789+-*/(). ")
    if not set(expression) <= allowed:
        return "ERROR: only digits and + - * / ( ) . are allowed"
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))  # noqa: S307
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {e}"


def fake_web_search(query: str) -> str:
    time.sleep(random.uniform(0.3, 1.0))
    canned = {
        "gdp of japan 2023": "Japan nominal GDP in 2023 was about 4.21 trillion USD.",
        "gdp of germany 2023": "Germany nominal GDP in 2023 was about 4.46 trillion USD.",
        "speed of light": "The speed of light in vacuum is 299,792,458 m/s.",
    }
    q = query.lower()
    for k, v in canned.items():
        if all(w in q for w in k.split()):
            return v
    return f"No reliable hits for '{query}'."


def get_weather(city: str) -> str:
    rng = random.Random(city.lower())
    return f"{city}: {rng.randint(-5, 35)}C, {rng.choice(['sunny', 'cloudy', 'rainy'])}"


TOOL_IMPLS = {"calculator": calculator, "fake_web_search": fake_web_search, "get_weather": get_weather}

TOOLS = [
    {"type": "function", "function": {
        "name": "calculator", "description": "Evaluate a simple arithmetic expression.",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
    {"type": "function", "function": {
        "name": "fake_web_search", "description": "Search the web for a factual snippet.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "get_weather", "description": "Get current weather for a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
]

SYSTEM = ("You are a careful research assistant. Use tools when you need facts, math, "
          "or weather. When you are done, give a short final answer.")


def run_query(question: str, *, tag: str, max_rounds: int = 8) -> str:
    trace_id = f"{tag}::{uuid.uuid4().hex[:8]}"
    headers = {"x-trace-id": trace_id, "x-trace-name": tag}
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]

    for _ in range(max_rounds):
        resp = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS, temperature=0,
            extra_headers=headers,
        )
        msg = resp.choices[0].message
        if not msg.tool_calls:
            print(f"\n[Q] {question}\n[A] {msg.content}\n   trace={trace_id}")
            return msg.content or ""
        messages.append(msg.model_dump(exclude_none=True))
        for tc in msg.tool_calls:
            fn = tc.function.name
            args = json.loads(tc.function.arguments or "{}")
            result = TOOL_IMPLS[fn](**args)
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": str(result)})
    return "(max rounds reached)"


DEMO = [
    ("easy-math", "Compute 123*47 + 980/4."),
    ("weather-and-math", "What's the weather in Tokyo and in Berlin? Then average the two temperatures."),
    ("research", "Compare the 2023 nominal GDPs of Japan and Germany. Which is larger and by what %?"),
]


def main() -> None:
    print(f"proxy base_url={BASE_URL}  model={MODEL}")
    if len(sys.argv) > 1:
        run_query(" ".join(sys.argv[1:]), tag="adhoc")
    else:
        for tag, q in DEMO:
            run_query(q, tag=tag)
    print("\nOpen the dashboard: http://localhost:4000/")


if __name__ == "__main__":
    main()
