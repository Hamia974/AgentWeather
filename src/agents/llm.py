"""Small Groq client (OpenAI-compatible chat API) with retries, logging and safe failure.

call_llm() never raises: it returns an LLMResult with ok=False and a status such as
'no_api_key', 'timeout', 'http_401', 'http_429', 'connection_error', 'empty_response'.
Every attempt is logged (prompt, response, latency, status); failed attempts also go to
the failure log. Callers must have a fallback for ok=False.
"""
import json
import re
import time
from dataclasses import dataclass

import requests

from src.utils.config import GROQ_API_KEY, GROQ_MODEL

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
TIMEOUT_S = 30
MAX_ATTEMPTS = 3
RETRY_STATUS = {408, 429, 500, 502, 503, 504}


@dataclass
class LLMResult:
    ok: bool
    text: str = ""
    status: str = ""
    error: str = ""
    latency_ms: float = 0.0
    attempts: int = 0


def _extract_text(data):
    try:
        return data["choices"][0]["message"]["content"] or ""
    except (KeyError, IndexError, TypeError):
        return ""


def call_llm(agent, system, prompt, logger=None, max_tokens=2000, temperature=0.2, sleep=time.sleep):
    model = GROQ_MODEL
    full_prompt = f"[SYSTEM]\n{system}\n\n[USER]\n{prompt}"

    def log(res, attempt):
        if logger:
            logger.log_call(agent, model, full_prompt, res.text, res.latency_ms, res.status, attempt, res.error)

    if not GROQ_API_KEY:
        res = LLMResult(False, status="no_api_key", error="GROQ_API_KEY is not set", attempts=1)
        log(res, 1)
        return res

    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_completion_tokens": max_tokens,
    }
    if model.startswith("openai/gpt-oss"):
        body["reasoning_effort"] = "low"  # shorter thinking = faster and cheaper

    res = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        started = time.perf_counter()
        wait = 2 ** attempt
        try:
            response = requests.post(GROQ_URL, headers=headers, json=body, timeout=TIMEOUT_S)
            latency = (time.perf_counter() - started) * 1000
            if response.status_code == 200:
                text = _extract_text(response.json())
                if text.strip():
                    res = LLMResult(True, text, "success", "", latency, attempt)
                    log(res, attempt)
                    return res
                res, retry = LLMResult(False, "", "empty_response", "model returned no text", latency, attempt), True
            else:
                res = LLMResult(False, "", f"http_{response.status_code}", response.text[:300], latency, attempt)
                retry = response.status_code in RETRY_STATUS
                if response.status_code == 429:
                    try:
                        wait = min(float(response.headers.get("retry-after", wait)), 15)
                    except ValueError:
                        pass
        except requests.Timeout as error:
            res, retry = LLMResult(False, "", "timeout", str(error)[:300], (time.perf_counter() - started) * 1000, attempt), True
        except requests.RequestException as error:
            res, retry = LLMResult(False, "", "connection_error", str(error)[:300], (time.perf_counter() - started) * 1000, attempt), True
        except ValueError as error:  # response was not valid JSON
            res, retry = LLMResult(False, "", "bad_response", str(error)[:300], (time.perf_counter() - started) * 1000, attempt), False

        log(res, attempt)
        if not retry or attempt == MAX_ATTEMPTS:
            break
        sleep(wait)
    return res


def parse_json(text):
    """Pull a JSON object out of model output (handles ```json fences and extra words)."""
    cleaned = re.sub(r"```(?:json)?", "", text).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in the model output")
    return json.loads(cleaned[start:end + 1])