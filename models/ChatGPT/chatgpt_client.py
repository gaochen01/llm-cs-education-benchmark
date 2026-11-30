import requests
import json
import time
import chardet
import random
import re
import hashlib


class ChatGPTClientWithRole:
    def __init__(self, api_key, site_url="", site_name="", provider=None, model_name=None, base_url=None):
        self.api_key = api_key
        self.site_url = site_url
        self.site_name = site_name
        self.last_request_time = 0
        self.min_request_interval = 1.0
        
        # 自动/显式选择提供商: 默认 openai；仅当 key 前缀为 sk-or- 时判定为 openrouter
        if provider is None:
            self.provider = "openrouter" if re.match(r"^sk-or-", str(api_key)) else "openai"
        else:
            self.provider = provider.lower()
            
        # 基础 URL 与默认模型
        if base_url:
            self.base_url = base_url
        else:
            if self.provider == "openrouter":
                self.base_url = "https://openrouter.ai/api/v1/chat/completions"
            else:
                self.base_url = "https://api.openai.com/v1/chat/completions"
                
        if model_name:
            self.model_name = model_name
        else:
            if self.provider == "openrouter":
                self.model_name = "openai/gpt-4o-mini"
            else:
                # 使用 OpenAI 的 gpt-5 模型
                self.model_name = "gpt-5"

    def _get_expert_role(self, file_path):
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

    def check_api_permissions(self):
        """检查API密钥权限和可用模型"""
        try:
            print(f" 检查API权限...")
            
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            # 检查模型列表
            models_url = self.base_url.replace("/chat/completions", "/models")
            response = requests.get(models_url, headers=headers, timeout=30)
            
            if response.status_code == 200:
                models_data = response.json()
                available_models = [model["id"] for model in models_data.get("data", [])]
                
                print(f"   可用模型数量: {len(available_models)}")
                # 检查GPT-5模型
                gpt5_models = [m for m in available_models if "gpt-5" in m]
                if gpt5_models:
                    print(f"    支持GPT-5模型: {gpt5_models}")
                else:
                    print(f"    不支持GPT-5模型")
                    # 显示可用的GPT模型
                    gpt_models = [m for m in available_models if "gpt" in m.lower()]
                    if gpt_models:
                        print(f"   可用的GPT模型: {gpt_models[:10]}...")  # 显示前10个
                
                return True
            else:
                print(f"    无法获取模型列表，状态码: {response.status_code}")
                return False
                
        except Exception as e:
            print(f"    检查API权限时出错: {str(e)}")
            return False

    def get_answer(self, text, question_type="single", file_path=""):
        """获取题目答案"""
        try:
            # 发送前的最小间隔节流，缓解 429
            now = time.time()
            elapsed = now - self.last_request_time
            if elapsed < self.min_request_interval:
                time.sleep(self.min_request_interval - elapsed + random.uniform(0, 0.2))
            time.sleep(random.uniform(0.2, 0.5))
            
            is_chinese = self._detect_question_language(text)
            expert_role = self._get_expert_role(file_path)
            output_language = "Chinese" if is_chinese else "English"
            
            system_prompt = f"""You are analyzing a {question_type}-choice question.
{expert_role}

Please provide your answer in JSON format:
{{
  "answerletter": "A",
  "reasoning": "Brief explanation",
  "confidence_answer_likert": "3",
  "classification": "Lower-order",
  "confidence_classification_likert": "3"
}}

Requirements:
- For single-choice: return exactly ONE letter
- For multiple-choice: return multiple letters (e.g., "AB", "BCD")
- Use uppercase letters only
- Keep reasoning concise (max 100 words)
- Provide explanation in {output_language}
- Rate confidence 1-5 (1=No confidence, 5=Highly confident)
- Use revised Bloom's taxonomy with the following grouping for this study:
- Lower-order: Remember (recall or recognize facts), Understand (explain or interpret concepts), and Apply (use a rule or procedure to solve a concrete problem).
- Higher-order: Analyze (examine relationships or structure), Evaluate (judge alternatives against criteria), and Create (produce an original solution or product).
- Apply belongs to Lower-order in this study.
- Classify the cognitive process required by the question, not its perceived difficulty, your answer correctness, or your confidence.
- If several cognitive processes are required, use the highest level necessary for a correct solution, not an optional more complex approach.
- Return exactly "Lower-order" or "Higher-order" in the classification field.
"""

            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            if self.provider == "openrouter":
                if self.site_url:
                    headers["HTTP-Referer"] = self.site_url
                if self.site_name:
                    headers["X-Title"] = self.site_name

            data = {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": text}
                ],
                "max_completion_tokens": 2000
            }

            response = requests.post(
                url=self.base_url,
                headers=headers,
                json=data,
                timeout=120
            )
            self.last_request_time = time.time()

            if response.status_code != 200:
                raise Exception(f"API请求失败，状态码: {response.status_code}, 响应: {response.text}")

            response_data = response.json()
            
            if "error" in response_data:
                raise Exception(f"API返回错误: {response_data['error']}")

            if not response_data.get("choices") or len(response_data["choices"]) == 0:
                raise Exception("API返回无效响应 (no choices)")

            choice = response_data["choices"][0]
            message = choice["message"]
            answer_content = message["content"]

            if not answer_content:
                result = {
                    "answerletter": "ERROR",
                    "reasoning": "API返回空内容",
                    "confidence_answer_likert": "1",
                    "classification": "Unknown",
                    "confidence_classification_likert": ""
                }
                return result

            try:
                answer_content = answer_content.strip()
                if answer_content.startswith("```json"):
                    answer_content = answer_content.replace("```json", "").replace("```", "").strip()
                elif answer_content.startswith("```"):
                    answer_content = answer_content.replace("```", "").strip()
                result = json.loads(answer_content)
            except json.JSONDecodeError:
                # 尝试从非JSON格式中提取信息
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
                    answer_line = re.search(
                        r'(?im)^[ \t]*(?:(?:final[ \t]+)?answers?[ \t]*:[ \t]*)?([A-F]+(?:[ \t,、]+[A-F]+)*)[ \t]*[.。]?[ \t]*$',
                        answer_content,
                    )
                    letters = re.findall(r'[A-F]', answer_line.group(1).upper()) if answer_line else []
                    answer = ''.join(sorted(set(letters))) if letters else "ERROR"
                    result = {
                        "answerletter": answer,
                        "reasoning": answer_content[:100],
                        "confidence_answer_likert": "2",
                        "classification": classification,
                        "confidence_classification_likert": ""
                    }

            print(f"ChatGPT API返回结果: {json.dumps(result, ensure_ascii=False, indent=2)}")
            return result

        except Exception as e:
            print(f"获取ChatGPT答案时发生错误: {str(e)}")
            raise

    def get_difficulty(self, text, file_path=""):
        """评估题目难度"""
        try:
            # 发送前的最小间隔节流
            now = time.time()
            elapsed = now - self.last_request_time
            if elapsed < self.min_request_interval:
                time.sleep(self.min_request_interval - elapsed + random.uniform(0, 0.2))
            time.sleep(random.uniform(0.2, 0.5))
            
            # 获取专家角色并构建难度评估的系统提示
            expert_role = self._get_expert_role(file_path)
            system_prompt = f"""You are an expert exam analyst and {expert_role.lower()}

Your task: Evaluate ONLY the difficulty of the given multiple-choice question.

Please analyze the question and rate its difficulty based on:
1. Cognitive complexity required
2. Knowledge depth needed
3. Problem-solving skills demanded
4. Conceptual understanding level

Provide your evaluation in JSON format with the following field:

1. Difficulty Rating (Field name: "difficulty_likert"):
   - Rate difficulty on a 5-point scale:
     1 = Very Easy (basic recall, simple facts)
     2 = Easy (straightforward application of concepts)  
     3 = Medium (moderate analysis or synthesis required)
     4 = Difficult (complex problem-solving, multiple concepts)
     5 = Extremely difficult (advanced analysis, expert-level knowledge)

Output Requirements:
1. Output ONLY a JSON object
2. NO Markdown, code blocks, or quotes
3. Keep the response concise

Example JSON Format:
{{
  "difficulty_likert": "3"
}}"""

            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            if self.provider == "openrouter":
                if self.site_url:
                    headers["HTTP-Referer"] = self.site_url
                if self.site_name:
                    headers["X-Title"] = self.site_name

            data = {
                "model": self.model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": text}
                ],
                "max_completion_tokens": 1000
            }

            response = requests.post(
                url=self.base_url,
                headers=headers,
                json=data,
                timeout=60
            )
            self.last_request_time = time.time()

            if response.status_code != 200:
                raise Exception(f"API请求失败，状态码: {response.status_code}, 响应: {response.text}")

            response_data = response.json()
            
            if "error" in response_data:
                raise Exception(f"API返回错误: {response_data['error']}")

            if not response_data.get("choices") or len(response_data["choices"]) == 0:
                raise Exception("API返回无效响应 (no choices)")

            choice = response_data["choices"][0]
            message = choice["message"]
            answer_content = message["content"]

            if not answer_content:
                return {"difficulty_likert": "3"}  # 默认中等难度

            try:
                answer_content = answer_content.strip()
                if answer_content.startswith("```json"):
                    answer_content = answer_content.replace("```json", "").replace("```", "").strip()
                elif answer_content.startswith("```"):
                    answer_content = answer_content.replace("```", "").strip()
                result = json.loads(answer_content)
            except json.JSONDecodeError:
                # 尝试从文本中提取难度等级
                difficulty_match = re.search(r'"difficulty_likert":\s*"([1-5])"', answer_content)
                if difficulty_match:
                    result = {"difficulty_likert": difficulty_match.group(1)}
                else:
                    # 如果无法解析，尝试从数字中提取
                    numbers = re.findall(r'[1-5]', answer_content)
                    if numbers:
                        result = {"difficulty_likert": numbers[0]}
                    else:
                        result = {"difficulty_likert": "3"}  # 默认中等难度

            print(f"ChatGPT 难度评估结果: {json.dumps(result, ensure_ascii=False, indent=2)}")
            return result

        except Exception as e:
            print(f"获取ChatGPT难度评估时发生错误: {str(e)}")
            return {"difficulty_likert": "3"}  # 出错时返回默认中等难度


def check_file_encoding(file_path):
    with open(file_path, 'rb') as file:
        raw_data = file.read()
        result = chardet.detect(raw_data)
        return result
