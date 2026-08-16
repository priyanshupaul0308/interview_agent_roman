"""
Small shared helpers used by both the Interviewer and Evaluator.

This module intentionally stays tiny: its only job is to safely turn raw
LLM text output into Python data structures, since LLMs occasionally wrap
JSON in markdown code fences or add stray commentary despite instructions.
"""

import json
import re
from typing import Any, Optional


class LLMResponseError(Exception):
    """Raised when the LLM response cannot be parsed into the expected structure."""


def extract_json(raw_text: str) -> Any:
    """Extract and parse a JSON object/array from raw LLM text output.

    Handles the common cases of the LLM wrapping the JSON in ```json ... ```
    code fences, or adding a little text before/after the JSON payload.

    Raises:
        LLMResponseError: if no valid JSON could be extracted.
    """

    if not raw_text or not raw_text.strip():
        raise LLMResponseError("The LLM returned an empty response.")

    text = raw_text.strip()

    # Strip markdown code fences like ```json ... ``` or ``` ... ```
    fence_match = re.search(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()

    # First, try parsing the text directly.
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Fall back to locating the outermost {...} or [...] block.
    candidate = _find_json_block(text)
    if candidate is None:
        raise LLMResponseError(
            "Could not locate valid JSON in the LLM response."
        )

    try:
        return json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise LLMResponseError(f"Malformed JSON in LLM response: {exc}") from exc


def _find_json_block(text: str) -> Optional[str]:
    """Find the first balanced {...} or [...] substring in text, if any."""

    for open_char, close_char in (("{", "}"), ("[", "]")):
        start = text.find(open_char)
        if start == -1:
            continue
        depth = 0
        for i in range(start, len(text)):
            if text[i] == open_char:
                depth += 1
            elif text[i] == close_char:
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
    return None


def clamp_score(value: Any, default: int = 0) -> int:
    """Clamp a score-like value into the 0-10 integer range."""

    try:
        score = int(round(float(value)))
    except (TypeError, ValueError):
        return default
    return max(0, min(10, score))