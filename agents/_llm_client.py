"""
Shared Gemini client factory. Every agent constructs its own client instance
but routes through this helper so the model name and API key are controlled
exclusively by config.py.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Dict, List

from google import genai
from google.genai import types

import config


_MODEL_CALL_LOCK = threading.Lock()
_MIN_REQUEST_INTERVAL_SECONDS = float(os.environ.get("GEMINI_MIN_REQUEST_INTERVAL_SECONDS", "0.5"))
_MAX_RETRY_ATTEMPTS = int(os.environ.get("GEMINI_MAX_RETRY_ATTEMPTS", "5"))
_BASE_BACKOFF_SECONDS = float(os.environ.get("GEMINI_BASE_BACKOFF_SECONDS", "1.5"))
_last_request_at = 0.0


def _is_transient_model_error(error: Exception) -> bool:
    message = str(error).lower()
    return (
        "503" in message
        or "429" in message
        or "unavailable" in message
        or "resource_exhausted" in message
        or "rate limit" in message
        or "too many requests" in message
        or "high demand" in message
    )


def get_client() -> genai.Client:
    if not config.GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Export it as an environment variable "
            "or add it to a .env file at the project root."
        )
    return genai.Client(api_key=config.GEMINI_API_KEY)


def call_model(
    client: genai.Client,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
) -> str:
    """Single entry point for model calls. Returns the concatenated text response."""
    global _last_request_at

    request_config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=temperature,
        max_output_tokens=max_tokens,
    )

    last_error: Exception | None = None
    for attempt in range(1, _MAX_RETRY_ATTEMPTS + 1):
        with _MODEL_CALL_LOCK:
            now = time.monotonic()
            elapsed = now - _last_request_at
            if elapsed < _MIN_REQUEST_INTERVAL_SECONDS:
                time.sleep(_MIN_REQUEST_INTERVAL_SECONDS - elapsed)

            try:
                response = client.models.generate_content(
                    model=config.MODEL_NAME,
                    contents=user_prompt,
                    config=request_config,
                )
                _last_request_at = time.monotonic()
            except Exception as error:
                _last_request_at = time.monotonic()
                last_error = error
                if not _is_transient_model_error(error) or attempt >= _MAX_RETRY_ATTEMPTS:
                    raise

        if last_error is None:
            text = getattr(response, "text", None)
            if text:
                return str(text).strip()

            out_parts: List[str] = []
            for candidate in getattr(response, "candidates", []) or []:
                content = getattr(candidate, "content", None)
                if content is None:
                    continue
                parts = getattr(content, "parts", None) or []
                for part in parts:
                    part_text = getattr(part, "text", None)
                    if part_text:
                        out_parts.append(str(part_text))
            return "".join(out_parts).strip()

        backoff = _BASE_BACKOFF_SECONDS * attempt
        time.sleep(backoff)
        last_error = None

    if last_error is not None:
        raise last_error
    return ""
