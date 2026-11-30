import pandas as pd
import json
import re
from datetime import datetime
from openpyxl.utils import get_column_letter
import os
import time

class ExamEvaluator:
    def __init__(self, client, model_name, total_score=0, max_retries=3, retry_delay=10):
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
                f"{self.model_name}_reasoning_content",
                f"{self.model_name}_confidence_answer_likert",
                f"{self.model_name}_classification",
                f"{self.model_name}_confidence_classification_likert",
                f"{self.model_name}_calc_time_s",
                f"{self.model_name}_whether_correct",
                f"{self.model_name}_score"
            ]
            for col in dataframe_add:
                df[col] = ""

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
                    
                    while retry_count < self.max_retries:
                        try:
                            print(f"尝试获取答案 (第{retry_count + 1}次)...")
                            ret = self.client.get_answer(
                                text, 
                                question_type=question_type, 
                                file_path=input_file
                            )
                            if ret:
                                break
                        except Exception as e:
                            last_error = str(e)
                            print(f"API调用失败: {last_error}，第{retry_count + 1}次重试...")
                            retry_count += 1
                            if retry_count < self.max_retries:
                                time.sleep(self.retry_delay)
                    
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
                        
                        df.loc[idx, f"{self.model_name}_answerletter"] = str(ret.get("answerletter", "")).strip().upper()
                        df.loc[idx, f"{self.model_name}_reasoning"] = str(ret.get("reasoning", ""))
                        df.loc[idx, f"{self.model_name}_reasoning_content"] = str(ret.get("reasoning_content", ""))
                        df.loc[idx, f"{self.model_name}_confidence_answer_likert"] = str(ret.get("confidence_answer_likert", ""))
                        df.loc[idx, f"{self.model_name}_classification"] = str(ret.get("classification", ""))
                        df.loc[idx, f"{self.model_name}_confidence_classification_likert"] = str(ret.get("confidence_classification_likert", ""))
                        
                        print("模型返回结果:")
                        print(json.dumps(ret, ensure_ascii=False, indent=2))
                        
                        model_answer_clean = ''.join(re.findall(r'[A-Z]', df.loc[idx, f"{self.model_name}_answerletter"]))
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

            total_score_row = {col: "" for col in df.columns}
            total_score_row[f'{self.model_name}_total_score'] = self.total_score
            total_score_df = pd.DataFrame([total_score_row])
            df = pd.concat([df, total_score_df], ignore_index=True)

            for col in df.columns:
                if df[col].dtype == 'object':
                    df[col] = df[col].apply(lambda x: 
                        x.encode('utf-8').decode('utf-8') 
                        if isinstance(x, str) else str(x))

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = os.path.dirname(output_file)
            file_name = os.path.basename(output_file)
            base_name = os.path.splitext(file_name)[0]
            ext = os.path.splitext(file_name)[1]
            new_output_file = os.path.join(output_dir, f"{base_name}_{timestamp}{ext}")
            
            print(f"\n保存结果到: {new_output_file}")
            with pd.ExcelWriter(new_output_file, engine='openpyxl') as writer:
                df.to_excel(writer, index=False)
                worksheet = writer.sheets['Sheet1']
                
                for idx, col in enumerate(df.columns):
                    if '_reasoning' in col or '_reasoning_content' in col:
                        worksheet.column_dimensions[get_column_letter(idx + 1)].width = 50
                    else:
                        worksheet.column_dimensions[get_column_letter(idx + 1)].width = 30
            
            print(f"\n评估完成！")
            print(f"总分: {self.total_score}/{total_questions}")
            print(f"结果已保存到: {new_output_file}")
            
            return new_output_file, self.total_score
        except Exception as e:
            raise Exception(f"处理文件时出错: {str(e)}")