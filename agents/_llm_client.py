"""
Shared Anthropic client factory. Every agent constructs its own client instance
but routes through this helper so the model name and API key are controlled
exclusively by config.py.
"""

from __future__ import annotations

from typing import List, Dict, Any
import anthropic

import config


def get_client() -> anthropic.Anthropic:
    if not config.ANTHROPIC_API_KEY:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Export it as an environment variable "
            "or add it to a .env file at the project root."
        )
    return anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)


def call_model(
    client: anthropic.Anthropic,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
) -> str:
    """Single entry point for model calls. Returns the concatenated text response."""
    response = client.messages.create(
        model=config.MODEL_NAME,
        max_tokens=max_tokens,
        temperature=temperature,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    # Collect text from content blocks (anthropic SDK returns a list of blocks).
    out_parts: List[str] = []
    for block in response.content:
        if getattr(block, "type", None) == "text":
            out_parts.append(block.text)
        elif isinstance(block, dict) and block.get("type") == "text":
            out_parts.append(block.get("text", ""))
    return "".join(out_parts).strip()
