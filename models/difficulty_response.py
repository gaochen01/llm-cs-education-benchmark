"""Parse the difficulty rating returned by any of the four model clients."""

import json
import re


RATING_KEYS = {"difficulty_likert", "difficulty", "difficulty_score", "difficulty_level", "likert"}
RATINGS = {"1", "2", "3", "4", "5"}


def _score(value):
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    text = str(value).strip()
    return text if text in RATINGS else ""


def _collect_fields(pairs):
    # Keep repeated rating keys visible when checking whether they agree.
    fields = dict(pairs)
    scores = {_score(value) for key, value in pairs if key.lower() in RATING_KEYS}
    if scores:
        fields["difficulty_likert"] = scores.pop() if len(scores) == 1 else ""
    return fields


def parse_difficulty(content):
    text = (content or "").strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1)
    try:
        result = json.loads(text, object_pairs_hook=_collect_fields)
    except json.JSONDecodeError:
        label, separator, value = text.partition(":")
        score = _score(value) if separator and label.strip().lower() in RATING_KEYS else ""
        return {"difficulty_likert": score}
    if isinstance(result, dict):
        result.setdefault("difficulty_likert", "")
        return result
    return {"difficulty_likert": _score(result)}
