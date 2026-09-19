import pandas as pd
import json
import os
from datetime import datetime
from openpyxl.utils import get_column_letter


class DifficultyEvaluator:
    def __init__(self, client, model_name, max_retries=3, retry_delay=8):
        self.client = client
        self.model_name = model_name
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def evaluate(self, input_file='', output_file=''):
        try:
            print(f"\n开始读取文件用于难度评估...")
            print(f"题目文件: {input_file}")

            df = pd.read_excel(input_file, engine='openpyxl')
            df.columns = [col.strip().lower() for col in df.columns]

            required_columns = ['question']
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                raise ValueError(f"题目文件缺少必要的列: {', '.join(missing_columns)}")

            add_cols = [
                f"{self.model_name}_difficulty_likert",
            ]
            for col in add_cols:
                df[col] = ""

            total_questions = len(df)
            sum_difficulty = 0
            count_valid = 0

            for idx, row in df.iterrows():
                print(f"\n处理第 {idx + 1}/{total_questions} 题 (难度评估)")
                try:
                    question_text = str(row['question']) if pd.notna(row['question']) else ''
                    if not question_text:
                        raise ValueError("问题文本为空")

                    choices = {}
                    for label in ['A', 'B', 'C', 'D', 'E']:
                        for key in [f"choices{label.lower()}", f"choices{label}"]:
                            if key in df.columns and pd.notna(row.get(key, None)):
                                text_val = str(row[key])
                                choices[label] = text_val
                                break

                    text = f"Question:\n{question_text}\n\nChoices:\n"
                    if choices:
                        for label, choice_text in choices.items():
                            text += f"{label}. {choice_text}\n"

                    # 调用难度评估
                    ret = self.client.get_difficulty(text=text, file_path=input_file)

                    difficulty_str = str(ret.get("difficulty_likert", "")).strip()
                    df.loc[idx, f"{self.model_name}_difficulty_likert"] = difficulty_str

                    if difficulty_str.isdigit():
                        val = int(difficulty_str)
                        if 1 <= val <= 5:
                            sum_difficulty += val
                            count_valid += 1
                except Exception as e:
                    print(f"! 处理出错: {str(e)}")

            avg_difficulty = round(sum_difficulty / count_valid, 2) if count_valid > 0 else ''

            summary_row = {col: "" for col in df.columns}
            summary_row[f"{self.model_name}_difficulty_avg"] = avg_difficulty
            df = pd.concat([df, pd.DataFrame([summary_row])], ignore_index=True)

            # 输出
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = os.path.dirname(output_file)
            base_name, ext = os.path.splitext(os.path.basename(output_file))
            new_output_file = os.path.join(output_dir, f"{base_name}_{timestamp}{ext}")

            print(f"\n保存难度评估结果到: {new_output_file}")
            with pd.ExcelWriter(new_output_file, engine='openpyxl') as writer:
                df.to_excel(writer, index=False)
                worksheet = writer.sheets['Sheet1']
                for idx, col in enumerate(df.columns):
                    worksheet.column_dimensions[get_column_letter(idx + 1)].width = 30

            print(f"\n难度评估完成！")
            if avg_difficulty != '':
                print(f"总体难度平均值: {avg_difficulty}")
            return new_output_file, avg_difficulty

        except Exception as e:
            raise Exception(f"处理文件时出错: {str(e)}")



