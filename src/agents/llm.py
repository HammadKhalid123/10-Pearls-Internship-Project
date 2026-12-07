import time
from typing import Callable
import requests

from src import config
from src.monitoring.logger import make_log_id, utc_now, write_log_records

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"


def call_llm_with_fallback(
    agent_name: str,
    run_id: str,
    prompt: str,
    fallback_fn: Callable[[], str],
    system_prompt: str = "You are a concise, accurate meteorological assistant.",
    push_to_hopsworks: bool = True,
    timeout: int = 25,
) -> tuple[str, str]:
    """Call Groq LLM API, log every call (prompt, response, latency, status),
    record failures in `agent_failure_logs`, and seamlessly fall back to `fallback_fn`.
    Returns: (output_text, source) where source is 'llm' or 'fallback'.
    """
    ts = utc_now().isoformat()
    log_id = make_log_id("llm")
    t0 = time.perf_counter()

    error_msg = ""
    response_text = ""
    status = "failed"

    if not config.GROQ_API_KEY:
        error_msg = "GROQ_API_KEY is not configured in environment."
    else:
        try:
            resp = requests.post(
                GROQ_API_URL,
                headers={
                    "Authorization": f"Bearer {config.GROQ_API_KEY}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": config.GROQ_MODEL,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.3,
                    "max_tokens": 1500,
                    "reasoning_effort": "low",
                },
                timeout=timeout,
            )
            if resp.status_code != 200:
                error_msg = f"HTTP {resp.status_code}: {resp.text[:300]}"
            else:
                body = resp.json()
                msg = body["choices"][0]["message"]
                response_text = (msg.get("content") or "").strip()
                if not response_text:
                    error_msg = "Empty response content from Groq API."
                else:
                    status = "success"
        except Exception as e:
            error_msg = f"{type(e).__name__}: {e}"

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    if status == "success":
        write_log_records(
            "agent_call_logs",
            [
                {
                    "log_id": log_id,
                    "run_id": run_id,
                    "timestamp": ts,
                    "agent_name": agent_name,
                    "model": config.GROQ_MODEL,
                    "prompt": prompt[:2000],
                    "response": response_text[:2000],
                    "latency_ms": latency_ms,
                    "status": "success",
                    "error": "",
                }
            ],
            push_to_hopsworks=push_to_hopsworks,
        )
        return response_text, "llm"

    # Log failure in BOTH agent_call_logs and agent_failure_logs, then invoke fallback
    fallback_text = fallback_fn()
    write_log_records(
        "agent_call_logs",
        [
            {
                "log_id": log_id,
                "run_id": run_id,
                "timestamp": ts,
                "agent_name": agent_name,
                "model": config.GROQ_MODEL,
                "prompt": prompt[:2000],
                "response": fallback_text[:2000],
                "latency_ms": latency_ms,
                "status": "failed",
                "error": error_msg[:500],
            }
        ],
        push_to_hopsworks=push_to_hopsworks,
    )
    write_log_records(
        "agent_failure_logs",
        [
            {
                "log_id": make_log_id("fail"),
                "run_id": run_id,
                "timestamp": ts,
                "agent_name": agent_name,
                "model": config.GROQ_MODEL,
                "prompt": prompt[:1000],
                "latency_ms": latency_ms,
                "error": error_msg[:500],
                "fallback_used": True,
            }
        ],
        push_to_hopsworks=push_to_hopsworks,
    )
    return fallback_text, "fallback"
