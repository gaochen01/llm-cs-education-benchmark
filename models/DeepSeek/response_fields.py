"""Recover response fields when DeepSeek provides only reasoning content."""
from models.answer_response import normalize_response, parse_answer_response


def parse_reasoning_response(reasoning):
    result = parse_answer_response(reasoning)
    if result.get("answerletter") in (None, "ERROR"):
        raise ValueError("reasoning_content 中没有明确答案")
    result["response_source"] = "reasoning_content"
    result["raw_response"] = reasoning
    return result
