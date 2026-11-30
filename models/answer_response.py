"""Read the answer and measurements explicitly reported by a model."""
import json
import re


def _letters(value):
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        value = ",".join(value)
    if not isinstance(value, str):
        return ""
    value = value.strip().upper()
    if not re.fullmatch(r"[A-F]+(?:[ \t,，、]+[A-F]+)*", value):
        return ""
    return "".join(sorted(set(re.findall("[A-F]", value))))


def answer_matches_key(answer, key):
    expected = _letters(key)
    return bool(expected) and _letters(answer) == expected


def _field_values(text, field, pattern):
    matches = re.finditer(
        rf'(?:^|[{{,])[ \t]*"?{field}"?[ \t]*[:：][ \t]*(?P<quote>"?)(?P<value>{pattern})(?P=quote)[ \t]*(?=[,}}\r\n]|$)',
        text, re.IGNORECASE | re.MULTILINE,
    )
    return [match["value"] for match in matches]


def _unique(values):
    values = set(values)
    return next(iter(values)) if len(values) == 1 else ""


def normalize_response(result):
    result = dict(result)
    if "answerletter" in result:
        result["answerletter"] = _letters(result["answerletter"]) or "ERROR"
    label = str(result.get("classification") or "").strip().lower()
    result["classification"] = {"higher-order": "Higher-order", "lower-order": "Lower-order"}.get(label, "Unknown")
    fields = ("confidence_answer_likert", "confidence_classification_likert")
    for field in fields:
        value = str(result.get(field) or "").strip()
        result[field] = value if value in ("1", "2", "3", "4", "5") else ""
    if result["classification"] == "Unknown":
        result["confidence_classification_likert"] = ""
    result["missing_fields"] = [key for key in ("classification", *fields) if result[key] in ("", "Unknown")]
    result["parse_status"] = "partial" if result["missing_fields"] or result.get("answerletter") in (None, "ERROR") else "complete"
    return result


def _text_answer(text):
    # Stop at the highest-priority field present, including conflicting or invalid finals.
    finals = re.findall(r"^[ \t]*final[ \t]+answers?[ \t]*[:：][ \t]*(.*?)[ \t.。]*$", text, re.I | re.M)
    if finals:
        return _unique(_letters(value) for value in finals) or "ERROR"
    fields = _field_values(text, "answerletter", r'[A-F]+(?:[ \t,，、]+[A-F]+)*')
    if fields:
        return _unique(_letters(value) for value in fields) or "ERROR"
    answers = re.findall(r"^[ \t]*answers?[ \t]*[:：][ \t]*(.*?)[ \t.。]*$", text, re.I | re.M)
    if answers:
        return _unique(_letters(value) for value in answers) or "ERROR"
    bare = [line.strip().rstrip(".。") for line in text.splitlines()
            if re.fullmatch(r"[A-F]+(?:[ \t,，、]+[A-F]+)*[.。]?", line.strip())]
    if bare:
        return _unique(_letters(value) for value in bare) or "ERROR"
    return _letters(text) if re.fullmatch(r"[a-f]", text) else ""


def _json_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result and str(result[key]).strip().casefold() != str(value).strip().casefold():
            if key in ("answerletter", "classification", "confidence_answer_likert", "confidence_classification_likert"):
                value = ""
        result[key] = value
    return result


def parse_answer_response(content, *, reasoning_fallback=""):
    text = (content or "").strip().replace("\r\n", "\n")
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.I | re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        result = json.loads(text, object_pairs_hook=_json_fields)
    except ValueError:
        result = None
    if isinstance(result, dict):
        result.setdefault("answerletter", "ERROR")
        return normalize_response(result)
    answer = _text_answer(text)
    if not answer and reasoning_fallback:
        return parse_answer_response(reasoning_fallback)
    result = {"answerletter": answer or "ERROR", "reasoning": text}
    result["classification"] = _unique(label.lower() for label in _field_values(text, "classification", "Higher-order|Lower-order"))
    for field, alias in (("confidence_answer_likert", "answer confidence"),
                         ("confidence_classification_likert", "classification confidence")):
        result[field] = _unique(_field_values(text, rf"(?:{field}|{alias})", "[1-5]"))
    return normalize_response(result)
