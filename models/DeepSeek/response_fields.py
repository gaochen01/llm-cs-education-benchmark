"""Preserve missing model measurements instead of inventing defaults."""
import json
import re

FIELDS = ('classification', 'confidence_answer_likert', 'confidence_classification_likert')


def normalize_response(result):
    result = dict(result)
    value = str(result.get('classification') or '').strip().lower()
    result['classification'] = {'higher-order': 'Higher-order', 'lower-order': 'Lower-order'}.get(value, 'Unknown')
    for field in FIELDS[1:]:
        value = str(result.get(field) or '').strip()
        result[field] = value if value in ('1', '2', '3', '4', '5') else ''
    if result['classification'] == 'Unknown':
        result['confidence_classification_likert'] = ''
    result['missing_fields'] = [field for field in FIELDS if not result[field] or result[field] == 'Unknown']
    result['parse_status'] = 'partial' if result['missing_fields'] else 'complete'
    return result


def parse_reasoning_response(reasoning):
    try:
        parsed = json.loads(reasoning.strip())
    except (ValueError, TypeError):
        parsed = None
    if isinstance(parsed, dict) and parsed.get('answerletter'):
        result = parsed
    else:
        match = re.search(r'(?im)^\s*(?:final\s+)?answers?\s*:\s*([A-F]+)\s*[.。]?\s*$', reasoning)
        if not match:
            raise ValueError('reasoning_content 中没有明确的 Answer 字段，不能猜测答案')
        result = {'answerletter': ''.join(sorted(set(match.group(1).upper()))), 'reasoning': reasoning}
        patterns = {
            'confidence_answer_likert': r'(?im)^\s*(?:confidence_answer_likert|answer confidence)\s*:\s*([1-5])\s*$',
            'confidence_classification_likert': r'(?im)^\s*(?:confidence_classification_likert|classification confidence)\s*:\s*([1-5])\s*$',
        }
        for field, pattern in patterns.items():
            match = re.search(pattern, reasoning)
            result[field] = match.group(1) if match else ''
        labels = {label.lower() for label in re.findall(
            r'(?:^|[,{])\s*"?classification"?\s*:\s*"?(Lower-order|Higher-order)"?\s*(?=[,}\r\n]|$)',
            reasoning, re.IGNORECASE | re.MULTILINE)}
        result['classification'] = next(iter(labels)).capitalize() if len(labels) == 1 else 'Unknown'
    result['response_source'] = 'reasoning_content'
    result['raw_response'] = reasoning
    return normalize_response(result)
