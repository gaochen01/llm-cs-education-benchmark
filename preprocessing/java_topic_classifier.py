
# Configuration added for the code distribution.
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[1]

# 导入所需库（后续可根据 deepseek V3 API 进行补充）
import os
from typing import List, Dict, Any
import pandas as pd
import requests
import time
import httpx

CATEGORIES = [
    "Collections and Generics",
    "Concurrency",
    "Exception Handling",
    "Input/Output (I/O)",
    "Language Fundamentals",
    "Object-Oriented Programming"
]

class DeepSeekClient:
    def __init__(self, api_key: str, model: str = "deepseek-chat", api_url: str = "https://api.deepseek.com/v1/chat/completions"):
        self.api_key = api_key
        self.model = model
        self.api_url = api_url
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        self.http_client = httpx.Client(
            timeout=httpx.Timeout(180.0, connect=30.0, read=150.0),
             )

    def classify(self, prompt: str) -> str:
        system_prompt = (
            "你是一名拥有Oracle Java认证资格的专家。请根据Oracle官方Java SE文档的技术模块划分标准，"
            "将以下中英文Java题目分配到最合适的主题。必须从以下6个主题中选择一个，不能选择其他主题，"
            "并只返回主题英文名称，不要输出编号、题目内容、选项、解释或其他内容：\n"
            + "\n".join([f"{i+1}. {cat}" for i, cat in enumerate(CATEGORIES)]) +
            "\n\n注意：必须从上述6个主题中选择，不能返回其他任何内容。"
        )
        data = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.2,
            "max_tokens": 4096
        }
        try:
            response = requests.post(self.api_url, headers=self.headers, json=data, timeout=60)
            response.raise_for_status()
            result = response.json()
            content = result["choices"][0]["message"]["content"]
            # 只取最后一行，去除多余内容
            category = content.strip().split('\n')[-1].strip()
            # 移除可能的编号前缀（如"1. "）
            if category and category[0].isdigit() and '. ' in category:
                category = category.split('. ', 1)[1]
            # 严格检查是否在预定义主题中
            if category not in CATEGORIES:
                print(f"分类结果不在预设的6个主题中: {category}")
                print(f"预设主题: {CATEGORIES}")
                return "未识别"
            return category
        except Exception as e:
            print(f"API调用失败: {e}")
            return "API调用失败"

def load_questions_from_excel(excel_path: str):
    """
    读取Excel文件，返回题目列表，每个元素为字典，包含Question和ChoicesA-F。
    """
    df = pd.read_excel(excel_path)
    questions = []
    for _, row in df.iterrows():
        question = {
            'Question': row.get('Question', ''),
            'ChoicesA': row.get('ChoicesA', ''),
            'ChoicesB': row.get('ChoicesB', ''),
            'ChoicesC': row.get('ChoicesC', ''),
            'ChoicesD': row.get('ChoicesD', ''),
            'ChoicesE': row.get('ChoicesE', ''),
            'ChoicesF': row.get('ChoicesF', '')
        }
        questions.append(question)
    return questions

def classify_with_deepseek(questions, client: DeepSeekClient, output_path: str):
    """
    批量调用 deepseek V3，对所有题目进行主题分类，并保存结果。
    """
    results = []
    for idx, q in enumerate(questions):
        # 构造提示词
        prompt = f"题目：{q['Question']}"
        category = client.classify(prompt)
        q_result = q.copy()
        q_result['分类结果'] = category
        results.append(q_result)
        print(f"已完成第{idx+1}/{len(questions)}题 分类: {category}")
        time.sleep(1)  # 防止API限流，可根据实际情况调整
    
    # 保存为Excel
    df = pd.DataFrame(results)
    df.to_excel(output_path, index=False)
    print(f"分类结果已保存到: {output_path}")
    # 统计并打印各主题数量
    print("\n各主题分类数量统计：")
    category_counts = df['分类结果'].value_counts()
    for cat, count in category_counts.items():
        print(f"{cat}: {count}")
    

if __name__ == "__main__":
    excel_path = str(_RELEASE_ROOT / 'data/Java/OCJP_all.xlsx')
    output_path = str(_RELEASE_ROOT / 'data/Java/OCJP分类结果.xlsx')
    all_questions = load_questions_from_excel(excel_path)
    print(f"共读取到{len(all_questions)}道题目。")
    # deepseek V3 API KEY
    api_key = _release_os.environ["DEEPSEEK_API_KEY"]
    client = DeepSeekClient(api_key, model="deepseek-chat")  # deepseek-chat = V3
    classify_with_deepseek(all_questions, client, output_path)
