"""
Query OpenRouter for free models that support tool use.
Run: python3 find_free_models.py
"""
import os
from dotenv import load_dotenv
from openai import OpenAI
import requests

load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")

# Fetch all available models
resp = requests.get(
    "https://openrouter.ai/api/v1/models",
    headers={"Authorization": f"Bearer {api_key}"}
)
models = resp.json().get("data", [])

# Filter: free (pricing.prompt == "0") and supports tool use
free_tool_models = []
for m in models:
    pricing = m.get("pricing", {})
    prompt_cost = pricing.get("prompt", "1")
    supports_tools = "tools" in m.get("supported_parameters", [])
    if str(prompt_cost) == "0" and supports_tools:
        free_tool_models.append(m["id"])

print(f"Found {len(free_tool_models)} free models with tool support:\n")
for mid in sorted(free_tool_models):
    print(f"  {mid}")

# Quick tool-call smoke test on the first result
if free_tool_models:
    test_model = free_tool_models[0]
    print(f"\nSmoke-testing: {test_model}")
    client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=api_key)
    try:
        r = client.chat.completions.create(
            model=test_model,
            messages=[{"role": "user", "content": "Call the test tool."}],
            tools=[{"type": "function", "function": {
                "name": "test", "description": "test", "parameters": {"type": "object", "properties": {}}
            }}],
            tool_choice="auto",
        )
        print(f"  OK — reply: {r.choices[0].message}")
    except Exception as e:
        print(f"  FAILED: {e}")
