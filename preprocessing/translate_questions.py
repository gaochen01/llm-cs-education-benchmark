"""Translate an exam workbook, validating each question and option before export."""
import os
import re
import tempfile
import time
from pathlib import Path

import pandas as pd
from openai import OpenAI

_RELEASE_ROOT = Path(__file__).resolve().parents[1]


def detect_language(text):
    """
    检测文本语言，返回 'chinese' 或 'english'
    """
    # 中文字符的正则表达式
    chinese_pattern = re.compile(r'[\u4e00-\u9fff]')
    
    # 统计中文字符数量
    chinese_chars = len(chinese_pattern.findall(text))
    
    # 去除代码部分，只分析文字描述
    # 移除常见的代码模式
    text_without_code = re.sub(r'[a-zA-Z_][a-zA-Z0-9_]*\s*[=\(\)\[\]\{\};,]', '', text)
    text_without_code = re.sub(r'public\s+|private\s+|static\s+|class\s+|void\s+|int\s+|String\s+', '', text_without_code)
    text_without_code = re.sub(r'new\s+[a-zA-Z_][a-zA-Z0-9_]*', '', text_without_code)
    text_without_code = re.sub(r'[a-zA-Z_][a-zA-Z0-9_]*\s*\([^)]*\)', '', text_without_code)
    
    # 计算去除代码后的总字符数
    total_chars = len(re.sub(r'\s+', '', text_without_code))
    
    if total_chars == 0:
        # 如果没有文字内容，检查是否有中文字符
        return 'chinese' if chinese_chars > 0 else 'english'
    
    # 如果中文字符占比超过20%，认为是中文（降低阈值）
    chinese_ratio = chinese_chars / total_chars
    return 'chinese' if chinese_ratio > 0.2 else 'english'


def parse_translation(text, columns, expected):
    headers = "|".join(re.escape(col) for col in columns)
    header = re.compile(rf"^[ \t]*({headers})[ \t]*[:：] ?(.*)$")
    values = {}
    current = None
    for line in (text or "").splitlines():
        match = header.match(line)
        if match:
            current, first = match.groups()
            if current in values:
                raise ValueError(f"Duplicate translated column: {current}")
            values[current] = [first] if first else []
        elif current is not None:
            values[current].append(line)
        elif line.strip():
            raise ValueError("Unexpected text before the first translated column")
    result = {col: "\n".join(values.get(col, [])).strip("\n") for col in columns}
    for col, value in result.items():
        if bool(value.strip()) != (col in expected):
            raise ValueError(f"Missing or unexpected translation for {col}")
    return result


def translate_row(row, columns, file_language, client):
    expected = [col for col in columns if pd.notna(row[col]) and str(row[col]).strip()]
    if not expected:
        return {col: "" for col in columns}
    combined_text = "\n".join(f"{col}: {row[col]}" for col in expected)
    # 使用文件级别的语言检测结果，而不是逐行检测
    if file_language == 'chinese':
        source_lang = "中文"
        target_lang = "英文"
        translation_direction = "中文到英文"
    elif file_language == 'english':
        source_lang = "英文"
        target_lang = "中文"
        translation_direction = "英文到中文"
    else:
        print("无法检测文件语言，默认按英文到中文翻译")
        source_lang = "英文"
        target_lang = "中文"
        translation_direction = "英文到中文"
    
    # 调用 API 翻译
    response = client.chat.completions.create(
        model="deepseek-chat",
        max_tokens=4000,  # 增加最大token数，防止截断
        messages=[
            {
                "role": "system",
                "content": (
                    f"你是一个专业的{source_lang}到{target_lang}翻译专家，专攻计算机科学和技术文档翻译。你的任务是将用户提供的{source_lang}内容翻译成{target_lang}。"
                    "请严格按照以下要求进行翻译：\n"
                    f"1. 将所有{source_lang}内容翻译成{target_lang}\n"
                    "2. 保持原有的格式和结构\n"
                    f"3. 保持列名不变（{', '.join(columns)}）\n"
                    f"4. 翻译要准确、自然、符合{target_lang}表达习惯\n"
                    "5. 对于编程术语，使用标准的技术术语\n"
                    "6. 保持代码部分不变，只翻译文字描述部分\n"
                    "7. 确保翻译严谨、专业，保持原意不变\n"
                    "8. 严禁返回任何答案、解释或注释\n"
                    "9. 不要添加任何括号内的说明文字\n"
                    "10. 只进行纯翻译，不要提供任何额外信息"
                )
            },
            {
                "role": "user",
                "content": (
                    f"请将以下{source_lang}内容翻译成{target_lang}，要求保持各列名({', '.join(columns)})及格式不变。\n"
                    "注意：只进行翻译，不要返回任何答案、解释或注释。\n\n"
                    f"{combined_text}"
                )
            }
        ]
    )
    
    return parse_translation(response.choices[0].message.content, columns, expected)


def translate_workbook(input_file, output_file, client):
    df = pd.read_excel(input_file)
    columns = [col for col in df.columns if re.fullmatch(r"question|choices[A-F]", str(col), re.I)]
    if not any(col.lower() == "question" for col in columns):
        raise ValueError("Input workbook needs a Question column")
    sample = " ".join(str(value) for row in df[columns].head(3).itertuples(index=False, name=None)
                      for value in row if pd.notna(value))
    file_language = detect_language(sample)
    translated = df.astype({col: object for col in columns})
    for pos, (idx, row) in enumerate(df.iterrows(), start=2):
        for attempt in range(1, 4):
            try:
                values = translate_row(row, columns, file_language, client)
                break
            except Exception as exc:
                if attempt == 3:
                    raise RuntimeError(f"Translation failed at Excel row {pos}: {exc}") from exc
                time.sleep(2)
        for col, value in values.items():
            translated.at[idx, col] = value
        time.sleep(0.5)

    output_file = Path(output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output_file.parent, suffix=".xlsx", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        translated.to_excel(temp_path, index=False)
        temp_path.replace(output_file)
    finally:
        temp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    client = OpenAI(base_url="https://api.deepseek.com/", api_key=os.environ["DEEPSEEK_API_KEY"])
    translate_workbook(_RELEASE_ROOT / "data/非专业/ICDL_single_english.xlsx",
                       _RELEASE_ROOT / "data/翻译文本/ICDL.chinese.xlsx", client)
