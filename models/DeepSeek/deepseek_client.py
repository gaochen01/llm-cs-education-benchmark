# deepseek_client.py

from openai import OpenAI
import json
import time
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import chardet
import requests.exceptions
import urllib3
import socket
import httpx
import random
import re

try:
    from .response_fields import normalize_response, parse_reasoning_response
except ImportError:
    from response_fields import normalize_response, parse_reasoning_response

class DeepSeekClientWithRole:
    def __init__(self, api_key):
        # 设置 OpenAI API 密钥和基础 URL
        self.api_key = api_key
        self.last_request_time = 0
        self.min_request_interval = 1.0
        
        # 配置httpx客户端 - 增加超时时间以应对复杂推理任务
        self.http_client = httpx.Client(
            timeout=httpx.Timeout(120.0, connect=15.0, read=100.0),  # 增加读取超时到100秒
            limits=httpx.Limits(max_keepalive_connections=1, max_connections=2),
            transport=httpx.HTTPTransport(retries=2)  # 减少传输层重试，让应用层处理
        )
        
        # 设置客户端 - 增加超时时间
        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.deepseek.com/v1",
            timeout=120.0,  # 增加客户端超时时间
            http_client=self.http_client
        )
        self.model_name = "deepseek-reasoner"
        
    def _get_expert_role(self, file_path):
        """根据文件路径获取专家角色提示"""
        if "Java" in file_path or "java" in file_path.lower():
            return """You are a Java expert answering choice-based questions. Please analyze based on:

1. Code logic and output prediction
2. Syntax and performance issue identification
3. Core concept understanding (multithreading, collections, OOP)
4. Complex scenario analysis (inheritance, exceptions, generics)

Please carefully analyze the question and provide accurate answers."""
        elif "CCNA" in file_path or "软考" in file_path:
            return """You are a network expert answering choice-based questions. Please focus on:

1. Network protocols and standards
2. Routing and switching technologies
3. Network security and troubleshooting
4. Network design and optimization

Please provide accurate answers based on your expertise."""
        elif "非专业" in file_path:
            return """You are an office worker who is proficient in office software applications and possesses extensive knowledge in this field. 
You have many years of practical experience and are well-versed in various office software operations.

Now you need to answer the following questions based on your existing knowledge and expertise.

Please choose the most standardized and efficient operation plan."""
        else:
            return """You are an expert in your field answering choice-based questions. Please note:

1. Carefully read the question requirements
2. Apply professional knowledge in analysis
3. Provide clear explanations
4. Ensure accurate and complete answers"""

    def _detect_question_language(self, text):
        """检测问题语言"""
        try:
            question_text = text.split("Question:\n")[1].split("\n\nChoices:\n")[0]
            return any('\u4e00' <= char <= '\u9fff' for char in question_text)
        except Exception:
            return False
    
    def _assess_question_complexity(self, text):
        """评估问题复杂度"""
        try:
            # 获取问题文本
            question_text = text.split("Question:\n")[1].split("\n\nChoices:\n")[0] if "Question:\n" in text else text
            
            # 复杂度指标
            complexity_indicators = [
                len(question_text) > 500,  # 问题长度
                question_text.count('\n') > 3,  # 多行问题
                any(keyword in question_text.lower() for keyword in [
                    'analyze', 'evaluate', 'compare', 'explain', 'calculate',
                    'trace', 'debug', 'optimize', 'design', 'implement',
                    '分析', '评估', '比较', '解释', '计算', '跟踪', '调试', '优化', '设计', '实现'
                ]),
                question_text.count('?') > 1,  # 多个问题
                any(keyword in question_text.lower() for keyword in [
                    'multiple', 'several', 'various', 'different', 'complex',
                    '多个', '几个', '各种', '不同', '复杂'
                ])
            ]
            
            # 如果满足3个或以上指标，认为是高复杂度
            if sum(complexity_indicators) >= 3:
                return "high"
            else:
                return "normal"
        except Exception:
            return "normal"  # 默认返回普通复杂度
            
    def _build_system_prompt(self, question_type, expert_role, is_chinese):
        """构建系统提示"""
        output_language = "Chinese" if is_chinese else "English"
        answer_format = "one option letter" if question_type == "single" else "multiple option letters (e.g., 'AB', 'ABC')"
        
        return f'''You are analyzing a {question_type}-choice question.
{expert_role}

CRITICAL INSTRUCTION: You MUST provide your answer in the message.content field as a JSON object.
Your response MUST be concise and within 4000 tokens.

Please answer each question according to the following requirements:

1. Provide the Answer (Field name: "answerletter"):
   - Choose the option letter(s) you believe is/are correct.
   - For {question_type}-choice questions, return {answer_format}.
   - Your answer should be in uppercase letters.
   - Single-choice: return exactly ONE uppercase letter.
   - Multiple-choice: there are at least TWO correct options. Evaluate A-E individually and return ALL correct letters concatenated in alphabetical order without any separators (e.g., AB, BCD). Do NOT use commas, spaces, or other characters.

2. Provide Explanation (Field name: "reasoning"):
   - Keep your explanation extremely concise (max 100 words).
   - Focus ONLY on the most critical reasoning points.
   - Use bullet points or numbered lists for clarity.
   - Provide the explanation in {output_language}.

3. Answer Confidence Rating (Field name: "confidence_answer_likert"):
   - Rate your confidence in your answer (1-5):
     - 1 = No confidence
     - 2 = Slightly confident
     - 3 = Somewhat confident
     - 4 = Confident
     - 5 = Highly confident

4. Question Classification (Field name: "classification"):
   - Use revised Bloom's taxonomy with the following grouping for this study:
   - Lower-order: Remember (recall or recognize facts), Understand (explain or interpret concepts), and Apply (use a rule or procedure to solve a concrete problem).
   - Higher-order: Analyze (examine relationships or structure), Evaluate (judge alternatives against criteria), and Create (produce an original solution or product).
   - Apply belongs to Lower-order in this study.
   - Classify the cognitive process required by the question, not its perceived difficulty, your answer correctness, or your confidence.
   - If several cognitive processes are required, use the highest level necessary for a correct solution, not an optional more complex approach.
   - Return exactly "Lower-order" or "Higher-order" in the classification field.

5. Classification Confidence Rating (Field name: "confidence_classification_likert"):
   - Rate your confidence in classification (1-5)

Output Requirements:
1. Output ONLY a JSON object in message.content
2. NO Markdown, code blocks, or quotes
3. All text in {output_language}
4. NO reasoning in message.content
5. Keep explanation under 100 words
6. Use bullet points for clarity

Example JSON Format:
{{
  "answerletter": "A",
  "reasoning": "• Key point 1\n• Key point 2",
  "confidence_answer_likert": "5",
  "classification": "Higher-order",
  "confidence_classification_likert": "5"
}}

Additional Example JSON for multiple-choice:
{{
  "answerletter": "BD",
  "reasoning": "• Reason 1\n• Reason 2",
  "confidence_answer_likert": "4",
  "classification": "Lower-order",
  "confidence_classification_likert": "4"
}}

IMPORTANT: Your analysis and reasoning should be in reasoning_content, but your final answer MUST be in message.content as a JSON object.'''

    @retry(
        stop=stop_after_attempt(5),  # 增加重试次数到5次
        wait=wait_exponential(multiplier=3, min=5, max=30),  # 增加等待时间，最大30秒
        retry=retry_if_exception_type((
            httpx.TimeoutException,
            httpx.ConnectError,
            httpx.RequestError,
            socket.timeout,
            Exception
        )),
        reraise=True
    )
    def get_answer(self, text, question_type="single", file_path=""):
        """获取答案"""
        try:
            # 增加随机延迟，避免请求过于频繁
            time.sleep(random.uniform(0.5, 1.0))
            
            # 检查问题复杂度，调整参数
            question_complexity = self._assess_question_complexity(text)
            if question_complexity == "high":
                print("检测到高复杂度问题，将使用更保守的参数设置")
                temperature = 0.1  # 降低温度以提高一致性
                max_tokens = 65536  # 使用API支持的最大token限制
            else:
                temperature = 0.3
                max_tokens = 32000  # 降低普通问题的token限制
            
            # 检测问题语言
            is_chinese = self._detect_question_language(text)
            
            # 获取专家角色
            expert_role = self._get_expert_role(file_path)
            
            # 构建系统提示
            system_prompt = self._build_system_prompt(
                question_type=question_type,
                expert_role=expert_role,
                is_chinese=is_chinese
            )
            
            print(f"正在调用API (model: {self.model_name})...")
            
            # 调用API
            try:
                print(f"发送请求到API...")
                print(f"请求参数: model={self.model_name}, max_tokens={max_tokens}, temperature={temperature}")
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": text}
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    top_p=0.9,
                    frequency_penalty=0.1,
                    presence_penalty=0.1
                )
                print("API请求已发送并收到响应")
            except Exception as api_error:
                error_type = type(api_error).__name__
                error_msg = str(api_error)
                print(f"API调用失败: {error_msg}")
                print(f"API错误类型: {error_type}")
                
                # 针对超时错误提供更详细的处理建议
                if "timeout" in error_msg.lower() or "APITimeoutError" in error_type:
                    print("检测到超时错误，这可能是由于:")
                    print("1. 问题过于复杂，需要更长的推理时间")
                    print("2. 网络连接不稳定")
                    print("3. API服务器负载过高")
                    print("将自动重试，请耐心等待...")
                
                raise
            
            # 解析响应
            if not response:
                raise Exception("API返回无效响应 (response is None)")
            
            print(f"API响应状态: {response.model_dump_json(indent=2)}")
                
            if not response.choices:
                raise Exception("API返回无效响应 (no choices in response)")
            
            if len(response.choices) == 0:
                raise Exception("API返回无效响应 (empty choices list)")
                
            message = response.choices[0].message
            if not message:
                raise Exception("API返回无效响应 (no message in choice)")
                
            # 检查content和reasoning_content
            ret_raw = message.content
            if not ret_raw and hasattr(message, 'reasoning_content') and message.reasoning_content:
                print("使用reasoning_content作为响应内容")
                reasoning = message.reasoning_content
                
                ret_raw = json.dumps(parse_reasoning_response(reasoning), ensure_ascii=False)

            if not ret_raw:
                print("警告: API返回的content为空且无法从reasoning_content提取答案")
                print(f"完整的响应对象: {response.model_dump_json(indent=2)}")
                raise Exception("API返回内容为空 (empty content)")
                
            print(f"API返回原始内容: {ret_raw[:200]}...")  # 只打印前200个字符
                
            # 清理和解析JSON
            ret_raw = ret_raw.strip()
            
            # 检查是否是完整的JSON
            if not ret_raw.startswith('{') or not ret_raw.endswith('}'):
                print("警告: 返回内容可能不完整，尝试修复...")
                # 尝试找到最后一个完整的JSON对象
                last_brace = ret_raw.rfind('}')
                if last_brace != -1:
                    ret_raw = ret_raw[:last_brace + 1]
                    print("已截取到最后一个完整的JSON对象")
            
            if ret_raw.startswith("```json"):
                ret_raw = ret_raw.replace("```json", "").replace("```", "").strip()
            
            try:
                result = json.loads(ret_raw)
                print("JSON解析成功")
                return normalize_response(result)
            except json.JSONDecodeError as json_error:
                print(f"JSON解析失败: {str(json_error)}")
                print(f"尝试清理后重新解析...")
                # 尝试清理后重新解析
                ret_raw = ret_raw.replace('\n', ' ').replace('\r', ' ')
                # 移除可能的转义字符
                ret_raw = ret_raw.replace('\\"', '"')
                try:
                    result = json.loads(ret_raw)
                    print("清理后JSON解析成功")
                    return normalize_response(result)
                except json.JSONDecodeError as json_error2:
                    print(f"清理后JSON解析仍然失败: {str(json_error2)}")
                    print(f"原始内容: {ret_raw}")
                    raise
                
        except Exception as e:
            print(f"获取答案时发生错误: {str(e)}")
            print(f"错误类型: {type(e).__name__}")
            raise

    def _build_difficulty_system_prompt(self, expert_role):
        return f'''You are an expert exam analyst and {expert_role}

Your task: Evaluate ONLY the difficulty of the given multiple-choice question.

Rating scale (Likert 1-5):
Topic difficulty score
- Assign a numerical difficulty to the question based on the following criteria:
1= Very simple: Almost no thought required, relying only on the basics to answer;
2=Simple: involves simple concepts and logic, short thinking process;
3 = medium: requires some analysis and multi-step reasoning;
4 = Difficult: requires advanced logical reasoning and in-depth analysis;
5= Extremely difficult: Very complex, involving interdisciplinary knowledge and long time thinking.
Evaluation considerations:
- Required prior knowledge and concepts involved
- Reasoning depth, calculation or code tracing complexity
- Ambiguity and trickiness of distractors (options)
- For programming, consider API/semantics/edge-cases; for networking, consider protocols/topologies/config nuance; for office tasks, consider steps and feature combinations
- If content includes [mask] or * redactions, infer via context and options

Output requirements:
1. Output ONLY a JSON object in message.content
2. Use exactly one field: "difficulty_likert" with a value in {{"1","2","3","4","5"}}
3. No markdown, no extra fields, no explanation

Example:
{{"difficulty_likert":"3"}}

Your thinking process will be captured separately in reasoning_content.'''

    @retry(
        stop=stop_after_attempt(5),  # 增加重试次数到5次
        wait=wait_exponential(multiplier=3, min=5, max=30),  # 增加等待时间，最大30秒
        retry=retry_if_exception_type((
            httpx.TimeoutException,
            httpx.ConnectError,
            httpx.RequestError,
            socket.timeout,
            Exception
        )),
        reraise=True
    )
    def get_difficulty(self, text, file_path=""):
        """获取难度评估"""
        try:
            time.sleep(random.uniform(0.5, 1.0))
            expert_role = self._get_expert_role(file_path)
            system_prompt = self._build_difficulty_system_prompt(expert_role)

            print(f"正在调用API进行难度评估 (model: {self.model_name})...")
            
            # 调用API
            try:
                print(f"发送难度评估请求到API...")
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": text}
                    ],
                    temperature=0.2,
                    max_tokens=200,
                    top_p=0.9,
                    frequency_penalty=0.1,
                    presence_penalty=0.1
                )
                print("难度评估API请求已发送")
            except Exception as api_error:
                print(f"难度评估API调用失败: {str(api_error)}")
                print(f"API错误类型: {type(api_error).__name__}")
                raise
            
            # 解析响应
            if not response:
                raise Exception("API返回无效响应 (response is None)")
            
            if not response.choices:
                raise Exception("API返回无效响应 (no choices in response)")
            
            if len(response.choices) == 0:
                raise Exception("API返回无效响应 (empty choices list)")
                
            message = response.choices[0].message
            if not message:
                raise Exception("API返回无效响应 (no message in choice)")
                
            # 检查content和reasoning_content
            ret_raw = message.content
            reasoning_content = ""
            
            if hasattr(message, 'reasoning_content') and message.reasoning_content:
                reasoning_content = message.reasoning_content
                print("检测到reasoning_content")
            
            if not ret_raw and reasoning_content:
                print("使用reasoning_content作为响应内容")
                # 从reasoning中提取难度
                try:
                    # 尝试找到难度数字
                    difficulty_match = re.search(r'\b([1-5])\b', reasoning_content)
                    if difficulty_match:
                        difficulty = difficulty_match.group(1)
                        result = {"difficulty_likert": difficulty}
                    else:
                        # 默认难度
                        result = {"difficulty_likert": "3"}
                    
                    result["reasoning_content"] = reasoning_content
                    print(f"从reasoning_content提取的难度评估结果: {json.dumps(result, ensure_ascii=False, indent=2)}")
                    return result
                    
                except Exception as e:
                    print(f"从reasoning_content提取难度时出错: {str(e)}")
                    # 返回默认值
                    result = {"difficulty_likert": "3", "reasoning_content": reasoning_content}
                    return result

            if not ret_raw:
                raise Exception("API返回的content为空且无法从reasoning_content提取")

            try:
                result = json.loads(ret_raw)
            except json.JSONDecodeError:
                # Fallback: try to extract a single digit 1-5 as difficulty
                match = re.search(r'\b([1-5])\b', ret_raw)
                if not match and reasoning_content:
                    match = re.search(r'\b([1-5])\b', reasoning_content)
                difficulty = match.group(1) if match else "3"
                result = {"difficulty_likert": difficulty}

            if "difficulty_likert" not in result:
                # Normalize possibly different key names
                for k in list(result.keys()):
                    if k.lower() in ["difficulty", "difficulty_score", "likert", "difficulty_level"]:
                        result["difficulty_likert"] = str(result[k]).strip()
                        break

            # sanitize value
            value = str(result.get("difficulty_likert", "3")).strip()
            value = re.sub(r"[^1-5]", "", value)[:1] or "3"
            result["difficulty_likert"] = value

            result["reasoning_content"] = reasoning_content
            print(f"API难度评估结果: {json.dumps(result, ensure_ascii=False, indent=2)}")
            return result

        except Exception as e:
            print(f"获取难度评估时发生错误: {str(e)}")
            raise

def check_file_encoding(file_path):
    """检查文件编码"""
    with open(file_path, 'rb') as file:
        raw_data = file.read()
        result = chardet.detect(raw_data)
        return result
