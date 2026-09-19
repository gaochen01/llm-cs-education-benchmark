
# Configuration added for the code distribution.
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[1]

import pandas as pd
import time  # 可选：用于控制请求速度
import os
import re
from openai import OpenAI

# 初始化 API 客户端（使用有效的 API Key）
# 从环境变量读取密钥，不提供内置密钥
api_key = _release_os.environ["DEEPSEEK_API_KEY"]
client = OpenAI(
    base_url="https://api.deepseek.com/",
    api_key=api_key
)

# 语言检测函数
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

# 测试API连接
def test_api_connection():
    try:
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": "Hello"}],
            max_tokens=10
        )
        print("API连接测试成功！")
        return True
    except Exception as e:
        print(f"API连接测试失败：{e}")
        return False

# 定义一个函数，对单行数据进行合并、调用翻译 API 并解析返回的结果
def translate_row(row, columns, file_language):
    # 使用传入的列名列表，动态适应不同的文件结构
    
    # 将 Excel 每一行内容构造为一个保持列标识的文本段
    combined_text = ""
    for col in columns:
        # 检查该列是否有值（允许部分为空）
        if pd.notnull(row[col]):
            combined_text += f"{col}: {row[col]}\n"
    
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
    
    # 提取翻译后的文本
    translated_text = response.choices[0].message.content.strip()
    
    # 初始化返回的字典，方便将翻译结果拆分到各个列中
    translated_row = {col: "" for col in columns}
    
    # 改进的解析逻辑：按列名分割内容
    current_column = None
    current_content = []
    
    for line in translated_text.splitlines():
        line = line.strip()
        if not line:
            continue
            
        # 检查是否是列名开头
        found_column = None
        for col in columns:
            if line.startswith(col + ":"):
                found_column = col
                break
        
        if found_column:
            # 保存之前列的内容
            if current_column and current_content:
                translated_row[current_column] = "\n".join(current_content).strip()
            
            # 开始新列
            current_column = found_column
            # 提取冒号后的内容
            content = line.split(":", 1)[1].strip()
            current_content = [content] if content else []
        else:
            # 继续当前列的内容
            if current_column:
                current_content.append(line)
    
    # 保存最后一列的内容
    if current_column and current_content:
        translated_row[current_column] = "\n".join(current_content).strip()
    
    return translated_row

# 测试API连接
print("正在测试API连接...")
if not test_api_connection():
    print("API连接失败，请检查API密钥是否有效。")
    exit(1)

# 读取 Excel 文件（假设文件名为 input.xlsx，且文件中已有指定的列）
input_file = str(_RELEASE_ROOT / 'data/非专业/ICDL_single_english.xlsx')
df = pd.read_excel(input_file)

# 动态获取列名
columns = df.columns.tolist()
print(f"检测到文件列名: {columns}")

# 检测文件整体语言
sample_text = ""
for idx in range(min(3, len(df))):
    for col in columns:
        if pd.notnull(df.iloc[idx][col]):
            sample_text += str(df.iloc[idx][col]) + " "
file_language = detect_language(sample_text)
print(f"检测到文件语言: {file_language}")
if file_language == 'chinese':
    print("将进行中文到英文的翻译")
elif file_language == 'english':
    print("将进行英文到中文的翻译")
else:
    print("语言检测不确定，将根据每行内容动态判断")

# 用于存放翻译后的结果，每一行为一个字典，键为各列名
translated_results = []
# 遍历 Excel 中的每一行进行翻译
for idx, row in df.iterrows():
    print(f"正在翻译第 {idx+1} 行...")
    max_retries = 3
    retry_count = 0
    
    while retry_count < max_retries:
        try:
            result = translate_row(row, columns, file_language)
            translated_results.append(result)
            break  # 成功则跳出重试循环
        except Exception as e:
            retry_count += 1
            print(f"第 {idx+1} 行翻译出错（尝试 {retry_count}/{max_retries}）：{e}")
            
            if retry_count >= max_retries:
                print(f"第 {idx+1} 行翻译失败，保留原始内容")
                # 若发生错误，保留原始内容而不是填充为空
                original_row = {col: row[col] if pd.notnull(row[col]) else "" for col in columns}
                translated_results.append(original_row)
            else:
                # 重试前等待更长时间
                time.sleep(2)
    
    # 可选：加延时以防止接口速率限制
    time.sleep(0.5)

# 将翻译后的字典列表转换成 DataFrame
df_translated = pd.DataFrame(translated_results)

# 保存到新的 Excel 文件中
output_file = str(_RELEASE_ROOT / 'data/翻译文本/ICDL.chinese.xlsx')
df_translated.to_excel(output_file, index=False)
print(f"翻译完成，结果已保存到 {output_file}")
