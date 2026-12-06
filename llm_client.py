import logging
import os
import time
import requests
import mock_llm

logger = logging.getLogger(__name__)
BASE_DELAY = 0.05

def call_llm(messages: list, temperature: float = 0.0, max_tokens: int = 300) -> str:
    """Send a chat completion request to mock_llm (or live OpenRouter if LLM_MODE=live) with retry on 429."""
    is_live = os.getenv("LLM_MODE", "").lower() == "live"
    url = os.getenv("OPENROUTER_URL", mock_llm.URL)
    api_key = os.getenv("OPENROUTER_API_KEY", "offline-mock-key") if is_live else "offline-mock-key"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }
    post_fn = requests.post if is_live else mock_llm.post

    for attempt in range(4):
        resp = post_fn(url, headers=headers, json=payload, timeout=30)
        if resp.status_code == 200:
            data = resp.json()
            choice = data["choices"][0]
            if choice.get("finish_reason") == "length":
                logger.warning("LLM output truncated (finish_reason='length').")
            return choice["message"]["content"]
        if resp.status_code == 429 and attempt < 3:
            time.sleep(BASE_DELAY * (2 ** attempt))
            continue
        raise RuntimeError(f"LLM API Error {resp.status_code}: {resp.text}")

if __name__ == "__main__":
    mock_llm.reset()
    r401 = mock_llm.post(mock_llm.URL, headers={}, json={"model": "x", "messages": [{"role": "user", "content": "hi"}]})
    r404 = mock_llm.post("https://wrong.url", headers={"Authorization": "Bearer k"}, json={"model": "x", "messages": []})
    print("Demo A (401 / 404):", r401.status_code, "/", r404.status_code)

    mock_llm.reset()
    r_len = mock_llm.post(mock_llm.URL, headers={"Authorization": "Bearer k"},
                          json={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 3})
    print("Demo B (max_tokens=3 finish_reason):", r_len.json()["choices"][0]["finish_reason"])

    mock_llm.reset()
    no_mem = call_llm([{"role": "user", "content": "What is my name?"}])
    with_mem = call_llm([
        {"role": "user", "content": "My name is Asha."},
        {"role": "assistant", "content": "Nice to meet you, Asha."},
        {"role": "user", "content": "What is my name?"}
    ])
    print("Demo C (Memory):", no_mem, "|", with_mem)

    mock_llm.reset()
    for _ in range(30):
        call_llm([{"role": "user", "content": "hi"}])
    print("Demo D (30 calls with retries) total post() calls:", mock_llm._state["calls"])