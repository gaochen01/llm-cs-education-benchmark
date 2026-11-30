
# Configuration added for the code distribution.
import os as _release_os
from pathlib import Path as _ReleasePath
_RELEASE_ROOT = _ReleasePath(__file__).resolve().parents[1]

import pandas as pd
import requests
import json
import re
from datetime import datetime
from openai import OpenAI

class DeepSeekClassifier:
    def __init__(self, api_key, model_name):
        self.api_key = api_key
        self.client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
        self.model_name = model_name

    def classify_questions(self, input_file='', output_file=''):
        # 从输入文件读取问题
        df = pd.read_excel(input_file)

        # 打印列名用于调试
        print("列名:", df.columns.tolist())

        # 添加新列以存储分类结果
        df['Categories'] = ''
        df['Category_Proportions'] = ''
        df['Classification_Description'] = ''
        df['Calc_Time_s'] = ''

        # 定义分类列表
        categories = [
            'Network Fundamentals', 
            'Network Access', 
            'IP Connectivity', 
            'IP Services', 
            'Security Fundamentals', 
            'Automation and Programmability'
        ]

        # 处理每个问题
        for idx, row in df.iterrows():
            print(f"处理第 {idx + 1} 个问题，共 {len(df)} 个")
            question_text = str(row["Question"])

            # 调用 prepare_prompt 方法生成发送给模型的提示信息
            prompt = self.prepare_prompt(question_text, categories)

            start_time = datetime.now()
            response = self.call_deepseek_api(prompt)
            end_time = datetime.now()
            duration = f"{(end_time - start_time).total_seconds():.2f}s"
            df.at[idx, 'Calc_Time_s'] = duration

            if response:
                # 解析响应
                categories_list, proportions_list, description = self.parse_response(response)
                df.at[idx, 'Categories'] = str(categories_list) if categories_list else 'ERROR'
                df.at[idx, 'Category_Proportions'] = str(proportions_list) if proportions_list else ''
                df.at[idx, 'Classification_Description'] = description
            else:
                df.at[idx, 'Categories'] = 'ERROR'

        # 将结果保存到输出文件
        df.to_excel(output_file, index=False)
        print(f"分类完成。结果已保存到 {output_file}")

    def prepare_prompt(self, question_text, categories):
        # 将分类列表转换为编号列表
        categories_str = '\n'.join([f"{i+1}. {cat}" for i, cat in enumerate(categories)])

        prompt = f'''
Please classify the following CCNA 200-301 exam question into the given topics. The question may relate to multiple topics; provide each topic and its proportion in your classification.

Question:
"{question_text}"

List of topics:
{categories_str}

Your response must be in JSON format as follows:

{{
  "categories": [category1, category2, ...],
  "category_proportions": [proportion1, proportion2, ...](Returns the full category name)",
  "classification_description": "Your explanation for the classification"
}}

Requirements:
1. Ensure that the sum of the proportions equals 1 (or 100%)
2. List the categories and their proportions in descending order by proportion (from highest to lowest)
3. In the classification description, explain the reasoning behind your classification
'''
        return prompt

    def call_deepseek_api(self, prompt):
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant"},
                    {"role": "user", "content": prompt},
                ],
                stream=False,
                timeout=30  # 添加30秒超时设置
            )
            ret = response.choices[0].message.content
            print(f"API 响应: {ret}")
            return ret
        except KeyboardInterrupt:
            print("\n程序被用户中断")
            return None
        except Exception as e:
            print(f"API 请求失败: {e}")
            return None

    def parse_response(self, response_text):
        try:
            # 从响应中提取 JSON
            json_pattern = re.search(r'\{.*\}', response_text, re.DOTALL)
            if json_pattern:
                response_json = json.loads(json_pattern.group())
                categories = response_json.get("categories", [])
                proportions = response_json.get("category_proportions", [])
                description = response_json.get("classification_description", "")
                return categories, proportions, description
            else:
                print("在响应中未找到有效的 JSON。")
                return None, None, None
        except json.JSONDecodeError as e:
            print(f"JSON 解析失败: {e}")
            return None, None, None

if __name__ == "__main__":
    api_key = _release_os.environ["DEEPSEEK_API_KEY"]
    classifier = DeepSeekClassifier(api_key=api_key, model_name="deepseek-chat")
    classifier.classify_questions(
        input_file=str(_RELEASE_ROOT / 'data/single_ccna_english.xlsx'),
        output_file=str(_RELEASE_ROOT / 'data/single_ccna_Classification.xlsx')
    )
