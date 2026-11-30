import pandas as pd
import json
import re
from datetime import datetime
from openpyxl.utils import get_column_letter
import os
import time
import random


class ExamEvaluator:
    def __init__(self, client, model_name, total_score=0, max_retries=5, retry_delay=30):
        self.client = client
        self.model_name = model_name
        self.total_score = total_score
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def evaluate(self, input_file='', answers_file='', output_file='', question_type='single'):
        try:
            print(f"\n开始读取文件...")
            print(f"题目文件: {input_file}")
            print(f"答案文件: {answers_file}")

            df = pd.read_excel(input_file, engine='openpyxl')
            df.columns = [col.strip().lower() for col in df.columns]
            df_answers = pd.read_excel(answers_file, engine='openpyxl')
            df_answers.columns = [col.strip().lower() for col in df_answers.columns]

            required_columns = ['question']
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                raise ValueError(f"题目文件缺少必要的列: {', '.join(missing_columns)}")

            if 'answers' not in df_answers.columns:
                raise ValueError("答案文件缺少必要的列: answers")

            if len(df) != len(df_answers):
                raise ValueError(f"题目文件和答案文件的行数不一致！题目文件: {len(df)}行，答案文件: {len(df_answers)}行")

            df['answers'] = df_answers['answers']

            dataframe_add = [
                f"{self.model_name}_answerletter",
                f"{self.model_name}_reasoning",
                f"{self.model_name}_confidence_answer_likert",
                f"{self.model_name}_classification",
                f"{self.model_name}_confidence_classification_likert",
                f"{self.model_name}_calc_time_s",
                f"{self.model_name}_whether_correct",
                f"{self.model_name}_score"
            ]
            for col in dataframe_add:
                df[col] = ""

            # 预先创建带时间戳的输出文件路径（整个评估过程中固定不变）
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = os.path.dirname(output_file)
            file_name = os.path.basename(output_file)
            base_name = os.path.splitext(file_name)[0]
            ext = os.path.splitext(file_name)[1]
            new_output_file = os.path.join(output_dir, f"{base_name}_{timestamp}{ext}")
            os.makedirs(output_dir or '.', exist_ok=True)

            # 定义保存进度的辅助函数：将当前 df 写入输出文件
            def save_progress(current_df: pd.DataFrame):
                try:
                    with pd.ExcelWriter(new_output_file, engine='openpyxl') as writer:
                        current_df.to_excel(writer, index=False)
                        worksheet = writer.sheets['Sheet1']
                        for idx_col, col_name in enumerate(current_df.columns):
                            if '_reasoning' in col_name:
                                worksheet.column_dimensions[get_column_letter(idx_col + 1)].width = 50
                            else:
                                worksheet.column_dimensions[get_column_letter(idx_col + 1)].width = 30
                except Exception as save_err:
                    print(f"保存进度失败: {str(save_err)}")

            print(f"将逐题保存结果到: {new_output_file}")

            total_questions = len(df)
            for idx, row in df.iterrows():
                print(f"\n处理第 {idx + 1}/{total_questions} 题")
                start_time = datetime.now()
                try:
                    if pd.isna(row["question"]):
                        raise ValueError("问题文本为空")

                    question_text = str(row["question"])
                    choices = {}
                    for label in ['A', 'B', 'C', 'D', 'E', 'F']:
                        choice_cols = [f"choices{label.lower()}", f"choices{label}"]
                        for choice_col in choice_cols:
                            if choice_col in df.columns and pd.notna(row[choice_col]):
                                choice_text = str(row[choice_col])
                                if "Correct Answer:" in choice_text:
                                    choice_text = choice_text.split("Correct Answer:")[0].strip()
                                if "Section:" in choice_text:
                                    choice_text = choice_text.split("Section:")[0].strip()
                                if not choice_text.strip():
                                    continue
                                choices[label] = choice_text
                                break

                    if not choices:
                        raise ValueError("未找到任何选项")

                    answers_text = str(row["answers"]).strip().upper()
                    text = f"Question:\n{question_text}\n\nChoices:\n"
                    for label, choice_text in choices.items():
                        text += f"{label}. {choice_text}\n"

                    # 在多选场景下添加明确的多选说明
                    if question_type == 'multiple':
                        instruction = (
                            "Instruction: This is a multiple-answer question. There may be more than one correct option. "
                            "Return all correct letters in alphabetical order, concatenated without separators (e.g., AB, BCD)."
                        )
                        text = instruction + "\n" + text

                    ret = None
                    retry_count = 0
                    last_error = None

                    for attempt in range(self.max_retries):
                        try:
                            if attempt == 0:
                                print(f"尝试获取答案 (第1次)...")
                            else:
                                print(f"重试获取答案 (第{attempt + 1}次)...")
                            ret = self.client.get_answer(
                                text,
                                question_type=question_type,
                                file_path=input_file
                            )
                            if ret:
                                break
                        except Exception as e:
                            last_error = str(e)
                            if attempt == 0:
                                print(f"API调用失败: {last_error}")
                            else:
                                print(f"API调用失败: {last_error}，第{attempt + 1}次尝试")
                            if attempt + 1 < self.max_retries:
                                # 使用指数退避策略
                                wait_time = self.retry_delay * (2 ** attempt)
                                print(f"等待 {wait_time} 秒后重试...")
                                time.sleep(wait_time)
                            else:
                                print(f"已达到最大重试次数 ({self.max_retries})，跳过此题")

                    if ret:
                        for key, value in ret.items():
                            if isinstance(value, str):
                                try:
                                    value = value.encode('latin1').decode('utf-8')
                                except UnicodeError:
                                    try:
                                        value = value.encode('utf-8').decode('utf-8')
                                    except UnicodeError:
                                        pass
                                ret[key] = value

                        df.loc[idx, f"{self.model_name}_answerletter"] = str(
                            ret.get("answerletter", "")).strip().upper()
                        df.loc[idx, f"{self.model_name}_reasoning"] = str(ret.get("reasoning", ""))
                        df.loc[idx, f"{self.model_name}_confidence_answer_likert"] = str(
                            ret.get("confidence_answer_likert", ""))
                        df.loc[idx, f"{self.model_name}_classification"] = str(ret.get("classification", ""))
                        df.loc[idx, f"{self.model_name}_confidence_classification_likert"] = str(
                            ret.get("confidence_classification_likert", ""))

                        print("模型返回结果:")
                        print(json.dumps(ret, ensure_ascii=False, indent=2))

                        model_answer_clean = ''.join(
                            re.findall(r'[A-Z]', df.loc[idx, f"{self.model_name}_answerletter"]))
                        correct_answer_clean = ''.join(re.findall(r'[A-Z]', answers_text))

                        model_answer_set = set(model_answer_clean)
                        correct_answer_set = set(correct_answer_clean)

                        if model_answer_set == correct_answer_set:
                            df.loc[idx, f"{self.model_name}_whether_correct"] = "Correct"
                            df.loc[idx, f"{self.model_name}_score"] = 1
                            self.total_score += 1
                            print("✓ 答案正确")
                        else:
                            df.loc[idx, f"{self.model_name}_whether_correct"] = "Incorrect"
                            df.loc[idx, f"{self.model_name}_score"] = 0
                            print("✗ 答案错误")
                            print(f"正确答案: {correct_answer_clean}")
                    else:
                        df.loc[idx, f"{self.model_name}_answerletter"] = "ERROR"
                        df.loc[idx, f"{self.model_name}_score"] = 0
                        print(f"! 经过{self.max_retries}次尝试后仍然无法获取答案")
                except Exception as e:
                    df.loc[idx, f"{self.model_name}_answerletter"] = "ERROR"
                    df.loc[idx, f"{self.model_name}_score"] = 0
                    print(f"! 处理出错: {str(e)}")
                finally:
                    end_time = datetime.now()
                    duration = (end_time - start_time).total_seconds()
                    df.loc[idx, f"{self.model_name}_calc_time_s"] = duration
                    print(f"处理时间: {duration:.2f}秒")
                    # 每处理完一道题，立即保存一次当前进度
                    save_progress(df)

                    # 在每道题之间添加随机延迟，避免请求过于频繁
                    if idx < total_questions - 1:  # 不是最后一题
                        delay = random.uniform(5, 15)  # 5-15秒随机延迟
                        print(f"等待 {delay:.1f} 秒后处理下一题...")
                        time.sleep(delay)

            total_score_row = {col: "" for col in df.columns}
            total_score_row[f'{self.model_name}_total_score'] = self.total_score
            total_score_df = pd.DataFrame([total_score_row])
            df = pd.concat([df, total_score_df], ignore_index=True)
            # 结束时做一次完整保存（包含总分行）
            # 保存前确保所有数据都是正确的编码
            for col in df.columns:
                if df[col].dtype == 'object':
                    df[col] = df[col].apply(lambda x:
                                            x.encode('utf-8').decode('utf-8')
                                            if isinstance(x, str) else str(x))

            print(f"\n保存最终结果到: {new_output_file}")
            save_progress(df)

            print(f"\n评估完成！")
            print(f"总分: {self.total_score}/{total_questions}")
            print(f"结果已保存到: {new_output_file}")

            return new_output_file, self.total_score
        except Exception as e:
            raise Exception(f"处理文件时出错: {str(e)}")