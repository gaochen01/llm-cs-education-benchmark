import pandas as pd
import json
import re
from datetime import datetime
from openpyxl.utils import get_column_letter
import os
import time


try:
    from .response_fields import normalize_response, parse_reasoning_response
except ImportError:
    from response_fields import normalize_response, parse_reasoning_response

class ExamEvaluator:
    def __init__(self, client, model_name, total_score=0, max_retries=5, retry_delay=10):
        self.client = client
        self.model_name = model_name
        self.total_score = total_score
        self.max_retries = max_retries  # 最大重试次数
        self.retry_delay = retry_delay  # 重试间隔（秒）

    def evaluate(self, input_file='', answers_file='', output_file='', question_type='single'):
        """
        评估题目答案
        Args:
            input_file: Excel题目文件路径
            answers_file: Excel答案文件路径
            output_file: 输出结果文件路径
            question_type: 题目类型，'single'表示单选题，'multiple'表示多选题
        """
        try:
            print(f"\n开始读取文件...")
            print(f"题目文件: {input_file}")
            print(f"答案文件: {answers_file}")
            
            # 读取题目文件时指定编码
            try:
                df = pd.read_excel(input_file, engine='openpyxl')
                # 标准化列名（去除空格，转换为小写）
                df.columns = [col.strip().lower() for col in df.columns]
            except Exception as e:
                raise Exception(f"读取题目文件失败: {str(e)}")
                
            try:
                df_answers = pd.read_excel(answers_file, engine='openpyxl')
                # 标准化列名
                df_answers.columns = [col.strip().lower() for col in df_answers.columns]
            except Exception as e:
                raise Exception(f"读取答案文件失败: {str(e)}")
            
            # 检查必要的列是否存在（使用小写列名）
            required_columns = ['question']
            missing_columns = [col for col in required_columns if col not in df.columns]
            if missing_columns:
                raise ValueError(f"题目文件缺少必要的列: {', '.join(missing_columns)}")
            
            if 'answers' not in df_answers.columns:
                raise ValueError("答案文件缺少必要的列: answers")
            
            # 确保 DataFrame 的所有列使用 UTF-8 编码
            for col in df.columns:
                if df[col].dtype == 'object':
                    df[col] = df[col].map(str, na_action='ignore')

            # 检查题目和答案文件的长度是否相同
            if len(df) != len(df_answers):
                raise ValueError(f"题目文件和答案文件的行数不一致！题目文件: {len(df)}行，答案文件: {len(df_answers)}行")

            # 将答案列添加到题目 DataFrame 中
            df['answers'] = df_answers['answers']

            # 添加新的列以存储模型的回答结果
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

            # 处理每一个问题
            total_questions = len(df)
            for idx, row in df.iterrows():
                print(f"\n处理第 {idx + 1}/{total_questions} 题")
                start_time = datetime.now()  # 将start_time移到try块外面
                try:
                    # 检查问题文本是否存在
                    if pd.isna(row["question"]):
                        raise ValueError("问题文本为空")
                    
                    question_text = str(row["question"])
                    choices = {}
                    for label in ['A', 'B', 'C', 'D', 'E', 'F']:
                        # 尝试不同大小写的列名
                        choice_cols = [f"choices{label.lower()}", f"choices{label}"]
                        for choice_col in choice_cols:
                            if choice_col in df.columns and pd.notna(row[choice_col]):
                                choice_text = str(row[choice_col])
                                # 如果选项文本包含 "Correct Answer:" 或 "Section:"，则只取之前的部分
                                if "Correct Answer:" in choice_text:
                                    choice_text = choice_text.split("Correct Answer:")[0].strip()
                                if "Section:" in choice_text:
                                    choice_text = choice_text.split("Section:")[0].strip()
                                if not choice_text.strip():
                                    continue
                                choices[label] = choice_text
                                break  # 找到匹配的列名后跳出内层循环

                    # 检查是否有选项
                    if not choices:
                        raise ValueError("未找到任何选项")

                    # 获取正确答案
                    if pd.isna(row["answers"]):
                        raise ValueError("答案为空")
                    answers_text = str(row["answers"]).strip().upper()

                    # 构建发送给模型的文本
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
                            
                            # 验证输入参数
                            if not text or not isinstance(text, str):
                                raise ValueError("问题文本无效")
                            
                            if not question_type or question_type not in ['single', 'multiple']:
                                raise ValueError(f"问题类型无效: {question_type}")
                            
                            # 打印调试信息
                            print(f"发送到API的问题类型: {question_type}")
                            print(f"问题文本长度: {len(text)} 字符")
                            
                            # 传入题目类型和文件路径给模型
                            ret = self.client.get_answer(
                                text, 
                                question_type=question_type, 
                                file_path=input_file
                            )
                            
                            # 验证API返回的内容
                            if not ret:
                                raise ValueError("API返回内容为空")
                            
                            print("\nAPI响应详情:")
                            print(f"响应类型: {type(ret)}")
                            print(f"响应内容: {json.dumps(ret, ensure_ascii=False, indent=2)}")
                            
                            # 检查content字段
                            if "content" in ret:
                                print(f"\nContent字段内容: {ret['content']}")
                                try:
                                    content_json = json.loads(ret['content'])
                                    print(f"Content JSON解析成功: {json.dumps(content_json, ensure_ascii=False, indent=2)}")
                                    ret = content_json
                                except json.JSONDecodeError as e:
                                    print(f"Content JSON解析失败: {str(e)}")
                            
                            if "reasoning_content" in ret and not ret.get("answerletter"):
                                ret = parse_reasoning_response(ret["reasoning_content"])
                            else:
                                ret = normalize_response(ret)
                            if not ret.get("answerletter"):
                                raise ValueError("API返回内容缺少 answerletter")

                            if ret:  # 如果成功获取到答案，跳出重试循环
                                break
                            
                        except json.JSONDecodeError as e:
                            last_error = f"JSON解析错误: {str(e)}"
                            print(f"{last_error}，第{retry_count + 1}次重试...")
                        except TimeoutError as e:
                            last_error = f"请求超时: {str(e)}"
                            print(f"{last_error}，第{retry_count + 1}次重试...")
                        except ValueError as e:
                            last_error = str(e)
                            print(f"API返回内容验证失败: {last_error}，第{retry_count + 1}次重试...")
                        except Exception as e:
                            last_error = str(e)
                            print(f"API调用失败: {last_error}，第{retry_count + 1}次重试...")
                            # 打印完整的错误堆栈
                            import traceback
                            print("详细错误信息:")
                            print(traceback.format_exc())
                        
                        retry_count += 1
                        if retry_count < self.max_retries:
                            # 根据错误类型和重试次数调整等待时间
                            if "timeout" in str(last_error).lower() or "APITimeoutError" in str(last_error):
                                # 超时错误使用指数退避，最大等待60秒
                                wait_time = min(self.retry_delay * (2 ** retry_count), 60)
                                print(f"检测到超时错误，使用指数退避策略")
                            elif "JSON" in str(last_error) or "解析" in str(last_error):
                                # JSON解析错误等待时间较短
                                wait_time = self.retry_delay
                            else:
                                # 其他错误使用线性增长
                                wait_time = self.retry_delay * retry_count
                            
                            print(f"等待 {wait_time} 秒后重试... (第{retry_count + 1}次重试)")
                            time.sleep(wait_time)
                    
                    if ret:
                        # 处理返回的数据，确保正确的编码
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
                        
                        # 存储结果
                        df.loc[idx, f"{self.model_name}_answerletter"] = str(ret.get("answerletter", "")).strip().upper()
                        df.loc[idx, f"{self.model_name}_reasoning"] = str(ret.get("reasoning", ""))
                        df.loc[idx, f"{self.model_name}_confidence_answer_likert"] = str(ret.get("confidence_answer_likert", ""))
                        df.loc[idx, f"{self.model_name}_classification"] = str(ret.get("classification", ""))
                        df.loc[idx, f"{self.model_name}_confidence_classification_likert"] = str(ret.get("confidence_classification_likert", ""))
                        
                        df.loc[idx, f"{self.model_name}_parse_status"] = ret.get("parse_status", "")
                        df.loc[idx, f"{self.model_name}_missing_fields"] = json.dumps(ret.get("missing_fields", []), ensure_ascii=False)
                        df.loc[idx, f"{self.model_name}_response_source"] = ret.get("response_source", "content")
                        df.loc[idx, f"{self.model_name}_raw_response"] = ret.get("raw_response", "")

                        # 打印模型返回的结果
                        print("模型返回结果:")
                        print(json.dumps(ret, ensure_ascii=False, indent=2))
                        
                        # 清洗和标准化答案
                        model_answer_clean = ''.join(re.findall(r'[A-Z]', df.loc[idx, f"{self.model_name}_answerletter"]))
                        correct_answer_clean = ''.join(re.findall(r'[A-Z]', answers_text))

                        # 转换为集合
                        model_answer_set = set(model_answer_clean)
                        correct_answer_set = set(correct_answer_clean)

                        # 比较集合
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

            # 在数据框的最后一行添加总分
            total_score_row = {col: "" for col in df.columns}
            total_score_row[f'{self.model_name}_total_score'] = self.total_score
            total_score_df = pd.DataFrame([total_score_row])
            df = pd.concat([df, total_score_df], ignore_index=True)

            # 保存前确保所有数据都是正确的编码
            for col in df.columns:
                if df[col].dtype == 'object':
                    df[col] = df[col].apply(lambda x: 
                        x.encode('utf-8').decode('utf-8') 
                        if isinstance(x, str) else str(x))

            # 使用 openpyxl 保存，并指定编码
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
                
                # 设置列宽
                for idx, col in enumerate(df.columns):
                    if '_reasoning' in col:
                        worksheet.column_dimensions[get_column_letter(idx + 1)].width = 50
                    else:
                        worksheet.column_dimensions[get_column_letter(idx + 1)].width = 30
            
            print(f"\n评估完成！")
            print(f"总分: {self.total_score}/{total_questions}")
            print(f"结果已保存到: {new_output_file}")
            
            return new_output_file, self.total_score
        except Exception as e:
            raise Exception(f"处理文件时出错: {str(e)}")
