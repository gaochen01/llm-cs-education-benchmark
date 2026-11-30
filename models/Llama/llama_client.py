import requests
import json
import time
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
import chardet
import random
import re

class LlamaClientWithRole:
    def __init__(self, api_key, site_url="", site_name=""):
        self.api_key = api_key
        self.site_url = site_url
        self.site_name = site_name
        self.last_request_time = 0
        self.min_request_interval = 1.0
        self.base_url = "https://openrouter.ai/api/v1/chat/completions"
        self.model_name = "meta-llama/llama-3.3-70b-instruct"
        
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
        try:
            question_text = text.split("Question:\n")[1].split("\n\nChoices:\n")[0]
            return any('\u4e00' <= char <= '\u9fff' for char in question_text)
        except Exception:
            return False
            
    def _build_system_prompt(self, question_type, expert_role, is_chinese):
        output_language = "Chinese" if is_chinese else "English"
        answer_format = "one option letter" if question_type == "single" else "multiple option letters (e.g., 'AB', 'ABC')"
        
        return f'''You are analyzing a {question_type}-choice question.
{expert_role}

CRITICAL INSTRUCTION: You MUST provide your answer in the message.content field as a JSON object.
Your response MUST be concise and within 4000 tokens.

Special Handling:
- Questions may contain '[mask]' (replaced words) or '*' (replaced characters).  Infer original content using context and options.
- For code (e.g., Java), prioritize syntax and logic analysis despite masks.
- If too ambiguous, choose the most likely answer and explain, or return "ERROR" with reasoning.

Please answer each question according to the following requirements:

1. Provide the Answer (Field name: "answerletter"):
   - Choose the correct option letter(s).
   - For {question_type}-choice questions, return {answer_format}.
   - Use uppercase letters.
   - Single-choice: return exactly ONE uppercase letter.
   - Multiple-choice: there are at least TWO correct options. Evaluate each listed option individually and return ALL correct letters concatenated in alphabetical order without any separators (e.g., AB, BCD). Do NOT use commas, spaces, or other characters.

2. Provide Explanation (Field name: "reasoning"):
   - Keep explanation concise (max 100 words).
   - Focus on critical reasoning points.
   - Use bullet points or numbered lists.
   - Provide explanation in {output_language}.

3. Answer Confidence Rating (Field name: "confidence_answer_likert"):
   - Rate confidence (1-5): 1 = No confidence, 5 = Highly confident

4. Question Classification (Field name: "classification"):
   - Use revised Bloom's taxonomy with the following grouping for this study:
   - Lower-order: Remember (recall or recognize facts), Understand (explain or interpret concepts), and Apply (use a rule or procedure to solve a concrete problem).
   - Higher-order: Analyze (examine relationships or structure), Evaluate (judge alternatives against criteria), and Create (produce an original solution or product).
   - Apply belongs to Lower-order in this study.
   - Classify the cognitive process required by the question, not its perceived difficulty, your answer correctness, or your confidence.
   - If several cognitive processes are required, use the highest level necessary for a correct solution, not an optional more complex approach.
   - Return exactly "Lower-order" or "Higher-order" in the classification field.

5. Classification Confidence Rating (Field name: "confidence_classification_likert"):
   - Rate confidence in classification (1-5)

Output Requirements:
1. Output ONLY a JSON object in message.content
2. NO Markdown, code blocks, or quotes
3. All text in {output_language}
4. Keep explanation under 100 words
5. Use bullet points for clarity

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
}}'''
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=10),
        retry=retry_if_exception_type((requests.exceptions.RequestException, Exception))
    )
    def get_answer(self, text, question_type="single", file_path=""):
        try:
            time.sleep(random.uniform(0.5, 1.0))
            is_chinese = self._detect_question_language(text)
            expert_role = self._get_expert_role(file_path)
            system_prompt = self._build_system_prompt(question_type, expert_role, is_chinese)
            
            print(f"正在调用Llama API通过OpenRouter (model: {self.model_name})...")
            
            # 构建请求头
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            # 添加可选的网站信息
            if self.site_url:
                headers["HTTP-Referer"] = self.site_url
            if self.site_name:
                headers["X-Title"] = self.site_name
            
            # 构建请求数据
            data = {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": text}
                ],
                "temperature": 0.3,
                "max_tokens": 4000,
                "top_p": 0.9,
                "frequency_penalty": 0.1,
                "presence_penalty": 0.1
            }
            
            # 发送请求
            response = requests.post(
                url=self.base_url,
                headers=headers,
                data=json.dumps(data),
                timeout=60
            )
            
            # 检查响应状态
            if response.status_code != 200:
                raise Exception(f"API请求失败，状态码: {response.status_code}, 响应: {response.text}")
            
            # 解析响应
            response_data = response.json()
            
            if "error" in response_data:
                raise Exception(f"API返回错误: {response_data['error']}")
            
            if not response_data.get("choices") or len(response_data["choices"]) == 0:
                raise Exception("API返回无效响应 (no choices)")
            
            answer_content = response_data["choices"][0]["message"]["content"]
            
            if not answer_content:
                raise Exception("API返回的content为空")
            
            try:
                # 清理和解析JSON
                answer_content = answer_content.strip()
                
                # 移除可能的代码块标记
                if answer_content.startswith("```json"):
                    answer_content = answer_content.replace("```json", "").replace("```", "").strip()
                elif answer_content.startswith("```"):
                    answer_content = answer_content.replace("```", "").strip()
                
                result = json.loads(answer_content)
            except json.JSONDecodeError:
                # Fallback: 更稳健地从文本中提取所有可能的选项字母
                answer_match = re.search(r'"answerletter":\s*"([A-F]+)"', answer_content)
                reasoning_match = re.search(r'"reasoning":\s*"([^"]*)"', answer_content)
                # Recover only an explicit, unambiguous classification field.
                labels = {label.lower() for label in re.findall(
                    r'(?:^|[,{])\s*"?classification"?\s*:\s*"?(Lower-order|Higher-order)"?\s*(?=[,}\r\n]|$)',
                    answer_content, re.IGNORECASE | re.MULTILINE)}
                classification = next(iter(labels)).capitalize() if len(labels) == 1 else "Unknown"

                if answer_match:
                    extracted = answer_match.group(1).upper()
                    letters = sorted(set(re.findall(r'[A-F]', extracted)))
                    answer = ''.join(letters) if letters else "ERROR"
                    reasoning = reasoning_match.group(1) if reasoning_match else "无法解析推理过程"
                    result = {
                        "answerletter": answer,
                        "reasoning": reasoning,
                        "confidence_answer_likert": "3",
                        "classification": classification,
                        "confidence_classification_likert": ""
                    }
                else:
                    # 最后的备选方案：从独立答案行中提取选项
                    answer_line = re.search(
                        r'(?im)^[ \t]*(?:(?:final[ \t]+)?answers?[ \t]*:[ \t]*)?([A-F]+(?:[ \t,、]+[A-F]+)*)[ \t]*[.。]?[ \t]*$',
                        answer_content,
                    )
                    letters = re.findall(r'[A-F]', answer_line.group(1).upper()) if answer_line else []
                    answer = ''.join(sorted(set(letters))) if letters else "ERROR"
                    result = {
                        "answerletter": answer,
                        "reasoning": answer_content[:200],
                        "confidence_answer_likert": "2",
                        "classification": classification,
                        "confidence_classification_likert": ""
                    }
            
            print(f"Llama API返回结果: {json.dumps(result, ensure_ascii=False, indent=2)}")
            return result
            
        except Exception as e:
            print(f"获取Llama答案时发生错误: {str(e)}")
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
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=2, min=2, max=10),
        retry=retry_if_exception_type((requests.exceptions.RequestException, Exception))
    )
    def get_difficulty(self, text, file_path=""):
        try:
            time.sleep(random.uniform(0.5, 1.0))
            expert_role = self._get_expert_role(file_path)
            system_prompt = self._build_difficulty_system_prompt(expert_role)

            print(f"正在调用API进行难度评估 (model: {self.model_name})...")
            
            # 设置请求头
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            # 添加可选的网站信息
            if self.site_url:
                headers["HTTP-Referer"] = self.site_url
            if self.site_name:
                headers["X-Title"] = self.site_name
            
            # 构建请求数据
            data = {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": text}
                ],
                "temperature": 0.2,
                "max_tokens": 200,
                "top_p": 0.9,
                "frequency_penalty": 0.1,
                "presence_penalty": 0.1
            }
            
            # 发送请求
            response = requests.post(
                url=self.base_url,
                headers=headers,
                data=json.dumps(data),
                timeout=60
            )
            
            # 检查响应状态
            if response.status_code != 200:
                raise Exception(f"API请求失败，状态码: {response.status_code}, 响应: {response.text}")
            
            # 解析响应
            response_data = response.json()
            
            if "error" in response_data:
                raise Exception(f"API返回错误: {response_data['error']}")
            
            if not response_data.get("choices") or len(response_data["choices"]) == 0:
                raise Exception("API返回无效响应 (no choices)")
            
            answer_content = response_data["choices"][0]["message"]["content"]
            
            if not answer_content:
                raise Exception("API返回的content为空")
            
            try:
                result = json.loads(answer_content)
            except json.JSONDecodeError:
                # Fallback: try to extract a single digit 1-5 as difficulty
                match = re.search(r'\b([1-5])\b', answer_content)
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

            print(f"Llama API难度评估结果: {json.dumps(result, ensure_ascii=False, indent=2)}")
            return result

        except Exception as e:
            print(f"获取Llama难度评估时发生错误: {str(e)}")
            raise

def check_file_encoding(file_path):
    with open(file_path, 'rb') as file:
        raw_data = file.read()
        result = chardet.detect(raw_data)
        return result 
