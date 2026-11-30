
# Configuration added for the code distribution.
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[1]

import requests
import time
import pandas as pd
from typing import List, Dict, Any

class DeepSeekClient:
    def __init__(self, api_key: str, model: str = "deepseek-chat", api_url: str = "https://api.deepseek.com/v1/chat/completions"):
        self.api_key = api_key
        self.model = model
        self.api_url = api_url
        self.headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

    def classify(self, prompt: str) -> str:
        system_prompt = """
        你是一名专业的考试题库分析师。你的任务是根据题目内容，将题目进行分类例如
        - Word Processing
        - Spreadsheets
        - Operating System & File Management
        - Online Essentials
        - IT Security

        可以自行归纳主题但必须参考ICDL和全国计算机二级MS Office官网考试大纲

        你必须严格遵守以下规则：
        
        1. 不要解释你的分类原因。
        2. 不要回答题目本身。
        3. 不要输出任何额外的文字或标点。
        4. 确保每个主题都包含中文或英文题目
        这里是一个例子：
        用户输入： "题目：在PowerPoint中，如何为幻灯片切换设置动画效果？"
        你的回答： "Presentation"
        """
        data = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.2
        }
        try:
            response = requests.post(self.api_url, headers=self.headers, json=data, timeout=60)
            response.raise_for_status()
            result = response.json()
            return result["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"API调用失败: {e}")
            return "API调用失败"

class OfficeTopicClassifier:
    @staticmethod
    def load_questions_from_excel(excel_path: str):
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

    def classify_with_deepseek(self, questions, client: DeepSeekClient, output_path: str):
        results = []
        for idx, q in enumerate(questions):
            lines = [f"题目：{q['Question']}"]
            for letter in "ABCDEF":
                value = q.get(f"Choices{letter}")
                if pd.notna(value) and str(value).strip():
                    lines.append(f"{letter}. {value}")
            prompt = "\n".join(lines)
            category = client.classify(prompt)
            q_result = q.copy()
            q_result['分类结果'] = category
            results.append(q_result)
            print(f"已完成第{idx+1}/{len(questions)}题 分类: {category}")
            time.sleep(1)
        
        df = pd.DataFrame(results)
        df.to_excel(output_path, index=False)
        print(f"分类结果已保存到: {output_path}")

        print("\n各主题分类数量统计：")
        category_counts = df['分类结果'].value_counts()
        for cat, count in category_counts.items():
            print(f"{cat}: {count}")

if __name__ == "__main__":
    # 1. 设置文件路径 (请修改为你的ICDL/Office题目文件)
    excel_path = str(_RELEASE_ROOT / 'data/非专业/非专业整体分类.xlsx')
    output_path = str(_RELEASE_ROOT / 'data/非专业/非专业整体分类结果.xlsx')

    # 2. 设置你的API Key
    api_key = _release_os.environ["DEEPSEEK_API_KEY"]
    # 3. 初始化并运行分类器
    classifier = OfficeTopicClassifier()
    client = DeepSeekClient(api_key, model="deepseek-chat")
    
    try:
        all_questions = classifier.load_questions_from_excel(excel_path)
        print(f"共读取到{len(all_questions)}道题目。")
        classifier.classify_with_deepseek(all_questions, client, output_path)
    except FileNotFoundError:
        print(f"错误: 找不到输入文件 {excel_path}。请确认文件路径是否正确。")
    except Exception as e:
        print(f"发生未知错误: {e}") 